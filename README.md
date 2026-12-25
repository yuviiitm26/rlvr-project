# RLVR: Reinforcement Learning with Verifiable Rewards

An end-to-end framework for training small language models (SLMs) to reason, write Python, and self-correct from compiler tracebacks using **Multi-Turn GRPO** inside a hardened POSIX execution sandbox.

**Core Principle:** The Python interpreter and unit tests are the reward function — zero human labeling, zero learned reward-model hacks.

> **Branch Guide:** `main` preserves the minimal Phase 6 baseline. The `iterations` branch contains the full 8-tier dense reward engine, `sys.settrace` execution coverage, AST cyclomatic complexity scoring, 3-phase curriculum learning, LR scheduling, and expanded MBPP split (374 train / 46 eval).

---

## Architecture

```mermaid
flowchart LR
    P["MBPP Problem\n(3-Phase Curriculum)"] --> LLM["Qwen2.5-1.5B-Instruct\n(4-bit Unsloth + LoRA)"]
    LLM -->|"<think> + Python code"| SB["POSIX Sandbox\n(setuid/setrlimit + timeout)"]
    SB -->|"stdout / traceback\n(Turn 1 → Turn 3)"| MDP["Multi-Turn MDP\n(-100 env token masking)"]
    MDP -->|"Execution + AST +\nsys.settrace metrics"| R["8-Tier Verifiable\nReward Scorecard"]
    R --> GRPO["GRPO + DAPO\n+ KL Penalty + μ-GRPO"]
    GRPO -->|"Linear Warmup +\nCosine Decay"| LLM
```

---

## Key Features (`iterations` branch)

* **Custom Multi-Turn GRPO Trainer ([`src/grpo_trainer.py`](src/grpo_trainer.py), [`src/train_rlvr.py`](src/train_rlvr.py))**: Implements PPO clipped surrogate loss, KL penalty against the reference policy (`beta_kl=0.04` fixed in the custom multi-turn loop, with an adaptive KL controller available in `GRPOTrainer.train_step()`), DAPO zero-variance batch skipping, `-100` loss masking over environment/prompt tokens, and inverse-frequency advantage scaling (μ-GRPO).
* **8-Tier Verifiable Reward Scorecard ([`src/rewards.py`](src/rewards.py))**:
  1. **Format Compliance (+0.2)** — `<think>...</think>` reasoning followed by fenced ` ```python ` code blocks.
  2. **Syntax & Compilation (+0.3)** — Independent credit for valid Python AST / runtime execution past syntax checks.
  3. **Logic & Execution Coverage (+1.0)** — Partial test pass ratio scaled by line execution coverage via a zero-dependency `sys.settrace()` hook (penalizes dead/hallucinated code) and adaptive turn discounting.
  4. **Algorithmic Speed (+0.5)** — Rewards fast passing solutions (`<0.1s`: +0.5, `<0.5s`: +0.2).
  5. **Length Penalty (-0.5 max)** — Discourages verbose rambling (`-0.05` per 1,000 characters).
  6. **Heuristic Process Reward (+0.5)** — Evaluates reasoning structure, planning, edge-case awareness, reflection, and complexity analysis inside `<think>` tags (`HeuristicPRM`, designed to be swappable with a neural PRM).
  7. **Self-Verification (+0.5)** — Rewards models that generate and pass their own assertions alongside the real tests.
  8. **AST Cyclomatic Complexity (-0.3 to +0.2)** — Rewards flat, readable Python (`complexity <= 3`: +0.2) and penalizes deeply nested branching/loops (`>10`: -0.3).
* **Hardened POSIX Sandbox ([`src/sandbox_grader.py`](src/sandbox_grader.py))**: Executes untrusted LLM code using `preexec_fn` privilege dropping (`os.setuid`, `os.setgid`, `os.setgroups([])`), kernel resource limits (`RLIMIT_AS`, `RLIMIT_CPU`, `RLIMIT_FSIZE`), minimal environment isolation, wall-clock timeouts, and output truncation.
* **3-Phase Curriculum Learning ([`src/data_loader.py`](src/data_loader.py))**: Loads `google-research-datasets/mbpp` (`sanitized`, 420 problems split **374 train / 46 eval**), auto-classifies difficulty from reference solutions (**285 Easy / 85 Medium / 4 Hard**), and stages training:
  * **Phase 1 (Steps 1–150):** Easy only
  * **Phase 2 (Steps 151–400):** Easy + Medium
  * **Phase 3 (Steps 401+):** All difficulties
* **Learning Rate Scheduling**: `SequentialLR` combining 10% linear warmup with cosine annealing decay.
* **Single-GPU Efficiency**: 4-bit QLoRA via Unsloth with Triton-fused RMSNorm patching (`src/fused_rmsnorm.py`), runnable on a single Kaggle Tesla T4 (16 GB VRAM).

---

## Results & Telemetry

### Phase 6 — Held-Out Evaluation (Baseline Pipeline)
Evaluated `Qwen2.5-1.5B-Instruct` on 20 held-out MBPP problems (greedy decoding, `temperature=0.0`, up to 3 self-correction turns):

| Model Setup | Held-Out Pass Rate |
| :--- | :--- |
| **Qwen2.5-1.5B-Instruct (Base)** | **15.0%** (3/20) |
| **RLVR Fine-Tuned (Phase 5, 2 epochs)** | **15.0%** (3/20) |

* **Takeaway:** Zero degradation (no reward hacking or catastrophic forgetting) under KL-anchored GRPO, alongside emergent `<think>` formatting and multi-turn traceback repair during training.

### Phase 7 — Full Pipeline Run (`iterations` branch, T4 GPU)
Trained with the 8-tier reward scorecard, 3-phase curriculum scheduler, and LR warmup + cosine decay. Run completed **224 / 748** GRPO steps (step 225 interrupted mid-rollout; checkpoints saved every 50 steps):

| Phase | Steps Completed | Steps With ≥1 Solved Rollout | Mean Rollout Reward |
| :--- | :--- | :--- | :--- |
| **Phase 1 (Easy)** | 150 | 6 / 150 (4.0%) | 0.081 |
| **Phase 2 (Easy + Medium)** | 74 | 4 / 74 (5.4%) | 0.037 |

* **Training Stability:** Mean KL divergence stayed tightly bounded at **0.0020** (max **0.0103**), mean clipped surrogate loss **-0.0003**, and LR smoothly warmed up from `3.14e-6` → `5.00e-5` before cosine decay.
* **MBPP Prompt Signature Fix (Implemented after Phase 7):** During Phase 7, `data_loader.py` passed only `row["prompt"]` without the target function name/signature from `test_list`, causing valid solutions to fail assertions on name mismatches. `data_loader.py` now extracts the exact leak-free `def ...:` signature via `ast` and appends it to every prompt.

![RLVR Phase 7 Training Telemetry](docs/phase7_training_metrics.png)

---

## Repository Structure

```text
rlvr-project/
├── src/
│   ├── train_rlvr.py        # Multi-turn GRPO training loop & checkpointing
│   ├── grpo_trainer.py      # Optimizer, GradScaler, LR scheduler & KL controller
│   ├── eval_rlvr.py         # Held-out MBPP evaluation script (Pass@1, Pass@K, JSON)
│   ├── evaluate_rlvr.py     # Legacy evaluation helper
│   ├── mdp.py               # Multi-turn MDP orchestrator & trajectory builder
│   ├── sandbox_grader.py    # POSIX sandbox + sys.settrace coverage instrumentation
│   ├── rewards.py           # 8-tier dense reward scorecard, HeuristicPRM, DAPO, μ-GRPO
│   ├── data_loader.py       # MBPP loader, AST signatures & CurriculumScheduler
│   ├── problems.py          # Local problem bank (fallback/testing)
│   ├── hf_llm.py            # Generation wrapper for HuggingFace/Unsloth models
│   ├── fused_rmsnorm.py     # Triton fused RMSNorm kernel patch
│   ├── verify_kernel.py     # Triton RMSNorm verification script
│   ├── radix_cache.py       # Radix cache utility
│   ├── patch_unsloth.py     # Autograd compatibility patch for Unsloth
│   ├── setup_sandbox.sh     # Linux sandbox user & directory initialization
│   └── test_sandbox.py      # Sandbox security validation suite
├── kaggle_deploy/           # Notebooks & API deployment scripts for Kaggle T4
├── eval_deploy/             # Evaluation notebook & Phase 6 report
├── tools/                   # Log analysis, plotting (plot_metrics.py) & sync utilities
├── docs/                    # Architecture notes, reports & telemetry plots
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variable template (no secrets committed)
└── .gitignore
```

---

## Quick Start

### 1. Environment & Credentials
```bash
pip install -r requirements.txt
cp .env.example .env  # or export KAGGLE_API_TOKEN / GITHUB_TOKEN in your shell
```
For Kaggle API scripts, either configure `~/.kaggle/kaggle.json` or set `KAGGLE_API_TOKEN`. **Never commit tokens or `.env` files.**

### 2. Run on Kaggle (Linux + GPU)
```bash
git clone -b iterations https://github.com/yuviiitm26/rlvr-project.git
cd rlvr-project
chmod +x src/setup_sandbox.sh
./src/setup_sandbox.sh
python src/train_rlvr.py --from_scratch 2>&1 | tee training_logs.txt
```

### 3. Plot Training Telemetry
```bash
python tools/plot_metrics.py --log_file training_logs.txt --output docs/phase7_training_metrics.png
```

---

## Roadmap
- [x] **Fix MBPP Prompt Signatures**: Extract leak-free target `def`/`class` signatures via AST and include them in prompts.
- [x] **Upgrade Evaluation Harness**: Auto-discover Phase 7 checkpoints and log Pass@1, Pass@K, self-correction lift, Turn-1 format compliance, difficulty breakdown, and error taxonomy to JSON.
- [ ] **Re-run Training & Evaluation on Kaggle**: Execute Phase 7+ with the fixed prompt signatures and benchmark the checkpoint vs. base model on the 46 held-out problems.
- [ ] **Scale Up**: Train 7B/8B coding models on larger multi-benchmark datasets with extended rollouts (A10G / L4 / A100).
