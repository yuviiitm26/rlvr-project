"""
Evaluation Script for RLVR (Phase 6 / Phase 7+).

Loads a fine-tuned QLoRA adapter (or the base model) and evaluates it on the
held-out MBPP eval split with rich multi-turn metrics:
  - Pass@1 (first-turn solve rate)
  - Pass@K (multi-turn solve rate with traceback self-correction)
  - Self-Correction Lift (problems rescued on turns 2..K)
  - Format Compliance % (<think> + ```python block)
  - Mean Final Reward, Avg Turns to Solve, Difficulty Breakdown, Error Taxonomy
  - Full JSON telemetry export (--output_json)
"""

import argparse
from collections import Counter, defaultdict
import json
import os
import torch

from unsloth import FastLanguageModel
from sandbox_grader import PythonJailGrader
from mdp import MultiTurnMDP, RewardConfig
from hf_llm import HuggingFaceLLM
from data_loader import load_benchmark
from rewards import format_compliance_reward


BASE_MODEL_NAME = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"

DEFAULT_CHECKPOINT_CANDIDATES = [
    "/kaggle/input/rlvr-project-phase-7/rlvr-project/grpo_saved_lora",
    "/kaggle/input/rlvr-project-phase-7/rlvr-project/grpo_checkpoint_epoch_2",
    "/kaggle/input/rlvr-project-phase-7/rlvr-project/grpo_checkpoint_epoch_1",
    "/kaggle/input/rlvr-project-phase-7/rlvr-project/grpo_checkpoint_step_200",
    "/kaggle/input/rlvr-project-phase-7/rlvr-project/grpo_checkpoint_step_150",
    "/kaggle/input/rlvr-project-phase-7/rlvr-project/grpo_checkpoint_step_100",
    "/kaggle/input/rlvr-project-phase-7/rlvr-project/grpo_checkpoint_step_50",
    "/kaggle/input/rlvr-project-phase-5/rlvr-project/grpo_saved_lora",
    "grpo_saved_lora",
    "grpo_checkpoint_step_200",
]


def resolve_model_path(explicit_path: str | None, base_model_name: str) -> tuple[str, str]:
    """Return (model_path_or_id, label) based on CLI override or auto-discovery."""
    if explicit_path:
        if explicit_path.lower() == "base":
            return base_model_name, f"base ({base_model_name})"
        if not os.path.exists(explicit_path):
            raise FileNotFoundError(f"Requested --lora_path does not exist: {explicit_path}")
        return explicit_path, explicit_path

    for candidate in DEFAULT_CHECKPOINT_CANDIDATES:
        if os.path.exists(candidate):
            return candidate, candidate

    return base_model_name, f"base ({base_model_name}, fallback — no LoRA checkpoint found)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RLVR model on held-out MBPP split.")
    parser.add_argument(
        "--model_name",
        type=str,
        default=BASE_MODEL_NAME,
        help="Base model ID used when --lora_path=base (default: unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit).",
    )
    parser.add_argument(
        "--lora_path",
        type=str,
        default=None,
        help="Path to LoRA checkpoint directory, or 'base' to evaluate the base model.",
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=4096,
        help="Max sequence length for inference (default: 4096).",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="mbpp",
        choices=["mbpp", "humaneval", "apps", "both", "jsonl"],
        help="Benchmark suite to evaluate on (default: mbpp).",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=None,
        help="Path to custom JSONL dataset when --benchmark=jsonl.",
    )
    parser.add_argument(
        "--max_problems",
        type=int,
        default=None,
        help="Optional cap on number of eval problems to run (default: all).",
    )
    parser.add_argument(
        "--max_turns",
        type=int,
        default=3,
        help="Maximum self-correction turns allowed per problem (default: 3).",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="eval_results.json",
        help="Where to write JSON evaluation summary and per-problem traces.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("RLVR Evaluation (Pass@1, Pass@K & Self-Correction Metrics)")
    print("=" * 60)

    _, eval_problems = load_benchmark(
        benchmark=args.benchmark,
        dataset_path=args.dataset_path,
        train_ratio=0.0,
    )
    if args.max_problems is not None:
        eval_problems = eval_problems[: args.max_problems]

    model_to_load, model_label = resolve_model_path(args.lora_path, args.model_name)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"[Model] Loading: {model_label} | Precision: {'BF16' if use_bf16 else 'FP16'}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_to_load,
        max_seq_length=args.max_seq_length,
        dtype=compute_dtype,
        load_in_4bit=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if not hasattr(tokenizer, "chat_template") or tokenizer.chat_template is None:
        tokenizer.chat_template = (
            "{% for message in messages %}"
            "{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n'}}"
            "{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
        )

    FastLanguageModel.for_inference(model)

    # Greedy decoding for deterministic evaluation
    llm = HuggingFaceLLM(
        model=model,
        tokenizer=tokenizer,
        temperature=0.0,
        max_new_tokens=1024,
        max_input_length=max(1024, args.max_seq_length - 1024),
    )
    grader = PythonJailGrader(use_sandbox=True)
    mdp = MultiTurnMDP(
        grader=grader,
        llm=llm,
        max_turns=args.max_turns,
        reward_config=RewardConfig(discount_gamma=0.9, format_reward_weight=0.5),
    )

    total = len(eval_problems)
    pass_at_1 = 0
    pass_at_k = 0
    self_corrected = 0
    format_compliant_t1 = 0
    total_reward = 0.0
    solved_turns = []
    turn1_errors = Counter()
    diff_stats = defaultdict(lambda: {"total": 0, "pass_at_1": 0, "pass_at_k": 0})
    records = []

    print(f"\n[Eval] Starting Evaluation on {total} problems (max_turns={args.max_turns})...")

    for i, problem in enumerate(eval_problems):
        diff = problem.get("difficulty", "unknown")
        print(f"\n--- Eval {i + 1}/{total} | {problem['id']} ({diff.upper()}) ---")

        # Pass problem directly so eval matches MultiTurnMDP.SYSTEM_PROMPT identically to training
        problem_dict = {
            "id": problem["id"],
            "description": problem["description"],
            "test_code": problem.get("test_code", ""),
            "io_tests": problem.get("io_tests"),
        }

        traj = mdp.run_episode(problem_dict)
        total_reward += traj.final_reward
        diff_stats[diff]["total"] += 1

        t1_passed = False
        t1_fmt = 0.0
        t1_error = "None"
        if traj.turns:
            t1 = traj.turns[0]
            t1_passed = bool(t1.execution_result.passed)
            t1_fmt = format_compliance_reward(t1.raw_response)
            if t1_fmt >= 1.0:
                format_compliant_t1 += 1
            if not t1_passed:
                t1_error = getattr(t1.execution_result, "error_type", "Unknown") or "Unknown"
                turn1_errors[t1_error] += 1

        if t1_passed:
            pass_at_1 += 1
            diff_stats[diff]["pass_at_1"] += 1

        if traj.solved:
            pass_at_k += 1
            diff_stats[diff]["pass_at_k"] += 1
            solved_turns.append(traj.num_turns)
            if not t1_passed and traj.num_turns > 1:
                self_corrected += 1

        status = "SOLVED" if traj.solved else "FAILED"
        rescued_tag = " [SELF-CORRECTED]" if (traj.solved and not t1_passed) else ""
        print(
            f"Result: {traj.num_turns} turns | Reward: {traj.final_reward:.2f} | "
            f"T1 Fmt: {t1_fmt:.1f} | {status}{rescued_tag}"
        )

        records.append(
            {
                "id": problem["id"],
                "difficulty": diff,
                "solved": traj.solved,
                "pass_at_1": t1_passed,
                "self_corrected": bool(traj.solved and not t1_passed),
                "num_turns": traj.num_turns,
                "final_reward": round(traj.final_reward, 4),
                "turn1_format_score": round(t1_fmt, 2),
                "turn1_error_type": t1_error,
            }
        )

    p1_pct = (pass_at_1 / total) * 100 if total else 0.0
    pk_pct = (pass_at_k / total) * 100 if total else 0.0
    lift_pct = pk_pct - p1_pct
    fmt_pct = (format_compliant_t1 / total) * 100 if total else 0.0
    mean_reward = (total_reward / total) if total else 0.0
    avg_turns_solved = (sum(solved_turns) / len(solved_turns)) if solved_turns else 0.0

    summary = {
        "model": model_label,
        "total_problems": total,
        "max_turns": args.max_turns,
        "pass_at_1": {"count": pass_at_1, "pct": round(p1_pct, 2)},
        "pass_at_k": {"count": pass_at_k, "pct": round(pk_pct, 2)},
        "self_correction_lift": {"rescued_count": self_corrected, "delta_pct_pts": round(lift_pct, 2)},
        "format_compliance_t1": {"count": format_compliant_t1, "pct": round(fmt_pct, 2)},
        "mean_final_reward": round(mean_reward, 4),
        "avg_turns_to_solve": round(avg_turns_solved, 2),
        "difficulty_breakdown": dict(diff_stats),
        "turn1_error_taxonomy": dict(turn1_errors.most_common()),
        "problems": records,
    }

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print(f"FINAL EVALUATION SUMMARY — {model_label}")
    print("=" * 60)
    print(f"Pass@1 (1st attempt)      : {pass_at_1}/{total} ({p1_pct:.1f}%)")
    print(f"Pass@{args.max_turns} (multi-turn)       : {pass_at_k}/{total} ({pk_pct:.1f}%)")
    print(f"Self-Correction Lift      : +{self_corrected} problems (+{lift_pct:.1f} pts)")
    print(f"Turn-1 Format Compliance  : {format_compliant_t1}/{total} ({fmt_pct:.1f}%)")
    print(f"Mean Final Reward         : {mean_reward:.3f}")
    print(f"Avg Turns (solved only)   : {avg_turns_solved:.2f}")
    print(f"Difficulty Breakdown      : {dict(diff_stats)}")
    print(f"Turn-1 Error Taxonomy     : {dict(turn1_errors.most_common())}")
    print(f"Saved detailed report to  : {args.output_json}")
    print("=" * 60)


if __name__ == "__main__":
    main()
