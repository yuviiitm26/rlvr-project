"""
Multi-Turn 'MURPHY-Style' GRPO Loop (RLVR)
Supports both Kaggle T4 (FP16, 1.5B) and Colab Pro A100/L4 (BF16, 7B Coder)
with MBPP AST function signatures, 3-phase curriculum learning, LR scheduling,
-100 environment token masking, and Google Drive checkpoint persistence.
"""

import argparse
import os
import sys

# Import unsloth BEFORE transformers/torch when possible so all kernel optimizations apply
from unsloth import FastLanguageModel

import torch
import torch.nn.functional as F
from torch.amp import autocast

from sandbox_grader import PythonJailGrader
from mdp import MultiTurnMDP, RewardConfig
from hf_llm import HuggingFaceLLM
from grpo_trainer import GRPOTrainer
from rewards import compute_grpo_advantages, should_skip_batch_dapo
from data_loader import get_mbpp_80_20, CurriculumScheduler


DEFAULT_MODEL_NAME = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"


def build_masked_trajectory(tokenizer, turns, max_length=4096):
    """
    Constructs the exact multi-turn trajectory input_ids and labels tensor
    WITHOUT duplicating earlier turns and WITH the system prompt preserved.

    Uses the complete conversation from turns[-1] and aligns assistant response
    spans via chat-template prefix diffs:
      - system prompt, user prompts, sandbox tracebacks, and assistant role
        headers are masked with -100 (IGNORE_INDEX)
      - only model-generated assistant tokens receive GRPO gradients
    """
    if not turns:
        return torch.empty((1, 0), dtype=torch.long), torch.empty((1, 0), dtype=torch.long)

    full_messages = list(turns[-1].prompt_messages) + [
        {"role": "assistant", "content": turns[-1].raw_response}
    ]

    input_ids = []
    labels = []
    consumed_text = ""

    for i, msg in enumerate(full_messages):
        if msg["role"] == "assistant":
            # Prefix up to the start of the assistant's generated text (includes role header)
            before_gen = tokenizer.apply_chat_template(
                full_messages[:i], tokenize=False, add_generation_prompt=True
            )
            after_gen = tokenizer.apply_chat_template(
                full_messages[: i + 1], tokenize=False, add_generation_prompt=False
            )

            # Mask any unconsumed context + assistant role header
            masked_chunk = before_gen[len(consumed_text) :]
            if masked_chunk:
                m_toks = tokenizer(masked_chunk, add_special_tokens=False).input_ids
                input_ids.extend(m_toks)
                labels.extend([-100] * len(m_toks))

            # Unmask assistant response tokens
            gen_chunk = after_gen[len(before_gen) :]
            if gen_chunk:
                g_toks = tokenizer(gen_chunk, add_special_tokens=False).input_ids
                input_ids.extend(g_toks)
                labels.extend(g_toks)

            consumed_text = after_gen
        else:
            # System or user message: mask completely
            upto_msg = tokenizer.apply_chat_template(
                full_messages[: i + 1], tokenize=False, add_generation_prompt=False
            )
            masked_chunk = upto_msg[len(consumed_text) :]
            if masked_chunk:
                m_toks = tokenizer(masked_chunk, add_special_tokens=False).input_ids
                input_ids.extend(m_toks)
                labels.extend([-100] * len(m_toks))
            consumed_text = upto_msg

    # Safe truncation to prevent shape mismatch
    input_ids = input_ids[:max_length]
    labels = labels[:max_length]

    return torch.tensor([input_ids], dtype=torch.long), torch.tensor([labels], dtype=torch.long)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-Turn GRPO (RLVR) Training Loop")
    parser.add_argument(
        "--model_name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help="Base HuggingFace/Unsloth model ID (e.g. unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit).",
    )
    parser.add_argument(
        "--from_scratch",
        "--scratch",
        action="store_true",
        help="Ignore auto-detected Kaggle checkpoints and train from --model_name.",
    )
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Explicit LoRA checkpoint directory to resume from.",
    )
    parser.add_argument(
        "--start_step",
        type=int,
        default=0,
        help="Global step to resume from when using --resume_from.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=".",
        help="Directory where checkpoints and final grpo_saved_lora are saved (e.g. Google Drive path).",
    )
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs (default: 2).")
    parser.add_argument("--group_size", type=int, default=4, help="GRPO rollouts G per problem (4 on T4, 6 on L4, 8 on A100).")
    parser.add_argument("--grad_accum_steps", type=int, default=4, help="Accumulate gradients over N informative prompts before optimizer step (default: 4).")
    parser.add_argument("--lr", type=float, default=5e-5, help="Peak learning rate (default: 5e-5; try 2e-5 for 7B).")
    parser.add_argument("--beta_kl", type=float, default=0.04, help="KL penalty coefficient (default: 0.04).")
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank (default: 16; try 32 on A100).")
    parser.add_argument("--max_seq_length", type=int, default=4096, help="Max sequence length (default: 4096).")
    parser.add_argument("--max_new_tokens", type=int, default=1024, help="Max tokens generated per turn (default: 1024).")
    parser.add_argument("--max_turns", type=int, default=3, help="Max self-correction turns per episode (default: 3).")
    parser.add_argument("--temperature", type=float, default=0.7, help="Rollout sampling temperature (default: 0.7).")
    parser.add_argument("--save_every", type=int, default=50, help="Save a checkpoint every N steps (default: 50).")
    parser.add_argument("--max_steps", type=int, default=None, help="Optional hard cap on total global steps.")
    parser.add_argument("--phase1_end", type=int, default=150, help="End step for Curriculum Phase 1 (Easy only).")
    parser.add_argument("--phase2_end", type=int, default=400, help="End step for Curriculum Phase 2 (Easy+Medium).")
    parser.add_argument(
        "--use_custom_rmsnorm",
        action="store_true",
        help="Enable custom Phase-3 Triton RMSNorm monkey-patch (optional; off by default to preserve Unsloth native kernels).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.use_custom_rmsnorm:
        from patch_unsloth import apply_unsloth_patch
        apply_unsloth_patch()

    os.makedirs(args.output_dir, exist_ok=True)

    # Auto-detect BF16 support (True on A100/L4/H100, False on T4)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    print("=" * 60)
    print("RLVR Multi-Turn GRPO Training (MBPP + -100 Masking)")
    print(f"GPU: {gpu_name} | Precision: {'BF16' if use_bf16 else 'FP16'}")
    print(f"Model: {args.model_name} | Group Size: {args.group_size} | Grad Accum: {args.grad_accum_steps} | LR: {args.lr}")
    print(f"Output Dir: {os.path.abspath(args.output_dir)}")
    print("=" * 60)

    train_problems, _ = get_mbpp_80_20()

    # Initialize the 3-Phase Curriculum Scheduler
    scheduler = CurriculumScheduler(
        train_problems,
        phase1_end=args.phase1_end,
        phase2_end=args.phase2_end,
    )

    # Resolve model / checkpoint path
    phase4_step50_path = "/kaggle/input/rlvr-project-phase-4/rlvr-project/grpo_checkpoint_step_50"
    phase2_path = "/kaggle/input/rlvr-project-phase-2-unsloth/grpo_saved_lora"

    start_step = args.start_step
    if args.resume_from:
        if not os.path.exists(args.resume_from):
            raise FileNotFoundError(f"--resume_from path not found: {args.resume_from}")
        print(f"[Model] Resuming from checkpoint: {args.resume_from} (start_step={start_step})...")
        model_to_load = args.resume_from
    elif not args.from_scratch and os.path.exists(phase4_step50_path):
        print(f"[Model] Warm Start: Resuming from Phase 4 Step 50: {phase4_step50_path}...")
        model_to_load = phase4_step50_path
        start_step = max(start_step, 50)
    elif not args.from_scratch and os.path.exists(phase2_path):
        print(f"[Model] Warm Start: Loading previously trained adapters from {phase2_path}...")
        model_to_load = phase2_path
    else:
        print(f"[Model] Starting from scratch with {args.model_name}...")
        model_to_load = args.model_name

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_to_load,
        max_seq_length=args.max_seq_length,
        dtype=compute_dtype,
        load_in_4bit=True,
    )

    # Only attach new LoRA adapters if we didn't already load a PEFT checkpoint
    if not hasattr(model, "peft_config"):
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.lora_r,
            lora_alpha=args.lora_r,
            lora_dropout=0,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing="unsloth",
        )
    else:
        print("[Model] Loaded existing LoRA adapters directly from checkpoint.")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if not hasattr(tokenizer, "chat_template") or tokenizer.chat_template is None:
        tokenizer.chat_template = (
            "{% for message in messages %}"
            "{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n'}}"
            "{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
        )

    grader = PythonJailGrader(use_sandbox=True)
    llm = HuggingFaceLLM(
        model=model,
        tokenizer=tokenizer,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        max_input_length=max(1024, args.max_seq_length - args.max_new_tokens),
    )
    mdp = MultiTurnMDP(
        grader=grader,
        llm=llm,
        max_turns=args.max_turns,
        reward_config=RewardConfig(discount_gamma=0.9, format_reward_weight=0.5),
    )

    # Calculate optimizer updates for LR Scheduler (scaled by grad_accum_steps)
    total_steps_per_epoch = len(train_problems)
    total_training_steps = args.epochs * total_steps_per_epoch
    if args.max_steps is not None:
        total_training_steps = min(total_training_steps, args.max_steps)
    grad_accum = max(1, args.grad_accum_steps)
    total_opt_steps = max(1, (total_training_steps + grad_accum - 1) // grad_accum)
    warmup_steps = max(5, int(total_opt_steps * 0.1))  # 10% warmup

    trainer = GRPOTrainer(
        model=model,
        tokenizer=tokenizer,
        group_size=args.group_size,
        lr=args.lr,
        beta_kl=args.beta_kl,
        total_steps=total_opt_steps,
        warmup_steps=warmup_steps,
        use_bf16=use_bf16,
    )

    # Fast-forward LR scheduler when resuming from a checkpoint
    resume_opt_steps = start_step // grad_accum
    if resume_opt_steps > 0 and hasattr(trainer, "scheduler") and trainer.scheduler is not None:
        for _ in range(resume_opt_steps):
            trainer.scheduler.step()
        print(f"[Scheduler] Fast-forwarded LR scheduler by {resume_opt_steps} opt steps (LR={trainer.scheduler.get_last_lr()[0]:.2e})")

    global_step = 0
    opt_step = resume_opt_steps
    accum_count = 0
    accum_loss = 0.0
    accum_kl = 0.0
    stop_early = False
    trainer.optimizer.zero_grad()

    def _run_optimizer_step():
        nonlocal opt_step, accum_count, accum_loss, accum_kl
        if accum_count == 0:
            return
        trainer.scaler.unscale_(trainer.optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), trainer.max_grad_norm)
        trainer.scaler.step(trainer.optimizer)
        trainer.scaler.update()
        trainer.optimizer.zero_grad()
        opt_step += 1

        if hasattr(trainer, "scheduler") and trainer.scheduler is not None:
            trainer.scheduler.step()
            current_lr = trainer.scheduler.get_last_lr()[0]
        else:
            current_lr = trainer.optimizer.param_groups[0]["lr"]

        print(
            f"  [GRPO Opt #{opt_step}] Loss: {accum_loss / accum_count:.4f} | "
            f"KL: {accum_kl / accum_count:.4f} | LR: {current_lr:.2e}"
        )
        accum_count = 0
        accum_loss = 0.0
        accum_kl = 0.0

    for epoch in range(args.epochs):
        print(f"\n{'=' * 40}")
        print(f"STARTING EPOCH {epoch + 1}/{args.epochs}")
        print(f"{'=' * 40}\n")

        epoch_problems = scheduler.get_epoch_problems(
            epoch=epoch,
            step_offset=global_step,
            total_steps_per_epoch=total_steps_per_epoch,
        )

        for _, problem in enumerate(epoch_problems):
            global_step += 1
            if global_step <= start_step:
                continue
            if args.max_steps is not None and global_step > args.max_steps:
                stop_early = True
                break

            current_phase = scheduler.get_current_phase(global_step)
            print(
                f"\n--- Epoch {epoch + 1} | Step {global_step} | "
                f"Phase {current_phase} ({problem['difficulty'].upper()}) | ID: {problem['id']} ---"
            )

            # Pass problem directly — MultiTurnMDP.SYSTEM_PROMPT is the single source of truth for formatting
            problem_dict = {
                "id": problem["id"],
                "description": problem["description"],
                "test_code": problem["test_code"],
            }

            trajectories = []
            model.eval()
            for g in range(trainer.group_size):
                traj = mdp.run_episode(problem_dict)
                trajectories.append(traj)
                status = "SOLVED" if traj.solved else "FAILED"
                print(f"  Rollout {g + 1}: {traj.num_turns} turns | Reward: {traj.final_reward:.2f} | {status}")

            rewards = [t.final_reward for t in trajectories]
            solved_flags = [t.solved for t in trajectories]
            if should_skip_batch_dapo(rewards, solved_flags=solved_flags):
                print("  [DAPO] Low/noise-only variance, skipping update.")
                continue

            codes = [t.turns[-1].extracted_code if t.turns else "" for t in trajectories]
            advantages = compute_grpo_advantages(rewards, codes=codes)

            # --- Multi-Turn MURPHY Backward Pass (with Gradient Accumulation) ---
            model.train()

            total_loss = 0.0
            total_kl = 0.0
            valid_trajs = 0

            for traj, adv in zip(trajectories, advantages):
                if not traj.turns:
                    continue

                input_ids, labels = build_masked_trajectory(
                    tokenizer, traj.turns, max_length=args.max_seq_length
                )
                input_ids = input_ids.to(model.device)
                labels = labels.to(model.device)

                # Reference policy log-probs (pi_ref via disabled LoRA adapters, for KL anchor)
                with torch.no_grad():
                    with model.disable_adapter():
                        with autocast(device_type="cuda", dtype=compute_dtype):
                            ref_outputs = model(input_ids=input_ids, return_dict=True)
                            ref_logits = ref_outputs.logits[:, :-1, :]
                            ref_labels = input_ids[:, 1:]
                            ref_log_probs = (
                                F.log_softmax(ref_logits.float(), dim=-1)
                                .gather(-1, ref_labels.unsqueeze(-1))
                                .squeeze(-1)
                            )

                # Current policy log-probs (pi_theta, with gradients)
                with autocast(device_type="cuda", dtype=compute_dtype):
                    outputs = model(input_ids=input_ids, return_dict=True)
                    logits = outputs.logits[:, :-1, :]
                    shift_labels = labels[:, 1:]
                    new_log_probs = (
                        F.log_softmax(logits.float(), dim=-1)
                        .gather(-1, input_ids[:, 1:].unsqueeze(-1))
                        .squeeze(-1)
                    )

                # Loss Mask (-100 ignored)
                loss_mask = (shift_labels != -100).float()
                if loss_mask.sum() == 0:
                    continue

                # On-policy GRPO surrogate loss: pi_old = stop_grad(pi_theta)
                old_log_probs = new_log_probs.detach()
                log_ratio = (new_log_probs - old_log_probs) * loss_mask
                ratio = torch.exp(log_ratio)

                adv_tensor = torch.tensor(adv, device=model.device, dtype=torch.float32)
                surr1 = ratio * adv_tensor
                surr2 = torch.clamp(ratio, 1.0 - trainer.clip_ratio, 1.0 + trainer.clip_ratio) * adv_tensor

                policy_loss = -torch.min(surr1, surr2)
                policy_loss = (policy_loss * loss_mask).sum() / loss_mask.sum()

                # Unbiased Schulman k3 KL estimator for D_KL(pi_theta || pi_ref) >= 0:
                # exp(log(pi_ref / pi_theta)) - log(pi_ref / pi_theta) - 1
                ref_log_ratio = torch.clamp((ref_log_probs - new_log_probs) * loss_mask, min=-20.0, max=20.0)
                kl = ((torch.exp(ref_log_ratio) - ref_log_ratio - 1.0) * loss_mask).sum() / loss_mask.sum()
                loss = (policy_loss + trainer.beta_kl * kl) / (trainer.group_size * grad_accum)

                trainer.scaler.scale(loss).backward()

                total_loss += policy_loss.item()
                total_kl += kl.item()
                valid_trajs += 1

                del ref_outputs, ref_logits, ref_labels, ref_log_probs
                del outputs, logits, shift_labels, new_log_probs, old_log_probs
                del log_ratio, ratio, ref_log_ratio, adv_tensor, surr1, surr2, policy_loss, kl, loss

            if valid_trajs == 0:
                continue

            step_loss = total_loss / valid_trajs
            step_kl = total_kl / valid_trajs
            accum_count += 1
            accum_loss += step_loss
            accum_kl += step_kl

            if accum_count >= grad_accum:
                _run_optimizer_step()
            else:
                current_lr = (
                    trainer.scheduler.get_last_lr()[0]
                    if hasattr(trainer, "scheduler") and trainer.scheduler is not None
                    else trainer.optimizer.param_groups[0]["lr"]
                )
                print(
                    f"  [GRPO] Loss: {step_loss:.4f} | KL: {step_kl:.4f} | "
                    f"LR: {current_lr:.2e} (accum {accum_count}/{grad_accum})"
                )

            # Mid-epoch checkpointing (saves to --output_dir, e.g. Google Drive)
            if args.save_every > 0 and global_step % args.save_every == 0:
                _run_optimizer_step()
                checkpoint_dir = os.path.join(args.output_dir, f"grpo_checkpoint_step_{global_step}")
                print(f"  [Save] Mid-epoch checkpoint to {checkpoint_dir}...")
                model.save_pretrained(checkpoint_dir)

        if stop_early:
            break

        _run_optimizer_step()
        checkpoint_dir = os.path.join(args.output_dir, f"grpo_checkpoint_epoch_{epoch + 1}")
        print(f"Saving epoch checkpoint to {checkpoint_dir}...")
        model.save_pretrained(checkpoint_dir)

    _run_optimizer_step()
    final_dir = os.path.join(args.output_dir, "grpo_saved_lora")
    print("=" * 60)
    print(f"Training Complete! Saving final QLoRA Adapters to {final_dir}")
    model.save_pretrained(final_dir)
    print("=" * 60)


if __name__ == "__main__":
    main()
