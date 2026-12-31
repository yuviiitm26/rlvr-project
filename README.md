# RLVR: Reinforcement Learning with Verifiable Rewards

An end-to-end post-training framework for teaching coding LLMs to reason, write Python, and self-correct from real compiler tracebacks using **Multi-Turn GRPO** inside a hardened POSIX execution sandbox.

**Core Principle:** The Python interpreter and unit tests are the reward function — zero human labeling, zero learned reward-model hacks.

> **Branch Guide:** `main` preserves the minimal security-hardened Phase 6 baseline. The `iterations` branch contains the full 8-tier dense reward engine, `sys.settrace` execution coverage, AST cyclomatic complexity scoring, leak-free AST function signatures, 3-phase curriculum learning, BF16 / Colab Pro L4 & A100 support, 4-prompt gradient accumulation, and `Qwen2.5-Coder-7B` results.

[![CI](https://github.com/yuviiitm26/rlvr-project/actions/workflows/ci.yml/badge.svg?branch=iterations)](https://github.com/yuviiitm26/rlvr-project/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yuviiitm26/rlvr-project/blob/iterations/colab_deploy/rlvr_colab_pro.ipynb)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-qwen2.5--coder--7b--rlvr--grpo--lora-yellow)](https://huggingface.co/yuviiitm/qwen2.5-coder-7b-rlvr-grpo-lora)

---

## Architecture & How GRPO Works

![Multi-Turn RLVR Architecture](docs/linkedin_architecture.png)

![How Multi-Turn GRPO Learns](docs/linkedin_grpo_explainer.png)

---

## Key Features (`iterations` branch)

* **Custom Multi-Turn GRPO Trainer ([`src/train_rlvr.py`](src/train_rlvr.py), [`src/grpo_trainer.py`](src/grpo_trainer.py))**:
  * On-policy PPO clipped surrogate (`pi_old = stop_grad(pi_theta)`) + unbiased non-negative **Schulman k3 KL** estimator against frozen $\pi_{\text{ref}}$ (`model.disable_adapter()`, `beta_kl=0.04`).
  * Exact prefix-diff multi-turn **`-100` loss masking** over system prompts, user prompts, sandbox tracebacks, and assistant role headers.
  * **Noise-aware DAPO** dynamic batch skipping + **`std_floor=0.1` advantage damping** (prevents small length/keyword differences on 4/4-pass batches from blowing up into `±1.5` advantages) + μ-GRPO duplicate-code scaling.
  * **4-prompt gradient accumulation** (`--grad_accum_steps 4`), auto-detected **`BF16` (A100/L4) / `FP16` (T4)** precision, and Google Drive checkpoint resume with LR scheduler fast-forwarding.
* **8-Tier Verifiable Reward Scorecard ([`src/rewards.py`](src/rewards.py))**:
  1. **Format Compliance (+0.2)** — `<think>...</think>` reasoning followed by a closed ` ```python ` solution block after `</think>`.
  2. **Syntax & Compilation (+0.3)** — Independent credit for valid Python AST / runtime execution past syntax/name/type checks.
  3. **Logic & Execution Coverage (+1.0)** — Partial test pass ratio scaled by bounded line execution coverage (`0.85 + 0.15 * cov_ratio`) via a zero-dependency `sys.settrace()` hook (excluding docstrings) and adaptive error-severity turn discounting.
  4. **Algorithmic Speed (+0.5)** — Rewards fast passing solutions (`<0.1s`: +0.5, `<0.5s`: +0.2).
  5. **Length Penalty (-0.5 max)** — Discourages verbose rambling (`-0.05` per 1,000 characters).
  6. **Heuristic Process Reward (+0.5)** — Evaluates reasoning structure, planning, edge-case awareness, reflection, and complexity analysis inside `<think>` (`HeuristicPRM`, swappable with a neural PRM).
  7. **Self-Verification (+0.5)** — Rewards models that write and pass their own assertions inside `<think>` alongside the real tests.
  8. **AST Cyclomatic Complexity (-0.3 to +0.2)** — Rewards flat, readable Python (`complexity <= 3`: +0.2) and penalizes deeply nested branching/loops (`>10`: -0.3).
* **Hardened POSIX Sandbox ([`src/sandbox_grader.py`](src/sandbox_grader.py))**: Executes untrusted LLM code using `preexec_fn` privilege dropping (`os.setuid`, `os.setgid`, `os.setgroups([])`), kernel resource limits (`RLIMIT_AS=1024MB`, `RLIMIT_CPU`, `RLIMIT_FSIZE`, `RLIMIT_NPROC=0`), minimal environment isolation, wall-clock timeouts, output truncation, and exact first-failure assertion/exception traceback reporting while still scoring all tests for partial credit.
* **YAML Experiment Configs & Configurable 8-Tier Rewards ([`configs/`](configs/), [`src/config_loader.py`](src/config_loader.py))**: Launch reproducible presets (`configs/qwen7b_l4.yaml`, `configs/qwen7b_a100.yaml`, `configs/qwen1.5b_t4.yaml`) via `--config`, override any field via CLI flags, and tune all 8 reward tier weights (or switch to `binary_only: true`) directly in YAML.
* **Pluggable Benchmarks & Competitive `stdio` Grading ([`src/data_loader.py`](src/data_loader.py), [`src/sandbox_grader.py`](src/sandbox_grader.py))**: Train or evaluate seamlessly on `--benchmark mbpp`, `--benchmark humaneval`, `--benchmark apps` (`codeparrot/apps` with `stdin`/`stdout` `grade_stdio()` support), `--benchmark both`, or your own custom `--benchmark jsonl --dataset_path my_problems.jsonl` (supporting both unit assertions and `io_tests`).
* **Batched Turn-1 Rollouts ([`src/hf_llm.py`](src/hf_llm.py), [`src/mdp.py`](src/mdp.py))**: Generates all `G` Turn-1 completions in a single left-padded batched forward pass (`generate_batch`), retrying only failed trajectories on Turns 2–3 (disable with `--no_batch_rollouts`).
* **Structured Telemetry, Export, Diff & Demo CLIs**:
  * `rlvr-train` / `rlvr-eval` + zero-dependency `metrics.jsonl`, optional `--wandb` and `--tensorboard` ([`src/telemetry.py`](src/telemetry.py)).
  * `rlvr-export` ([`src/export_model.py`](src/export_model.py)): Export LoRA, merged 16-bit/4-bit, or GGUF weights to local disk or Hugging Face Hub with auto-generated Model Cards.
  * `rlvr-compare` ([`src/compare_evals.py`](src/compare_evals.py)): Paired Base vs. RLVR comparison with Fail→Pass / Pass→Fail problem diffs, McNemar's $\chi^2$, Markdown tables, and charts.
  * `rlvr-demo` ([`src/demo_app.py`](src/demo_app.py)): Interactive Gradio multi-turn self-correction playground (supports zero-GPU `--mock` mode) & telemetry inspector.

---

## Results & Telemetry

### Phase 8 — `Qwen2.5-Coder-7B-Instruct` on Colab Pro NVIDIA L4 (22 GB, BF16)
**Published QLoRA Adapters:** [`yuviiitm/qwen2.5-coder-7b-rlvr-grpo-lora`](https://huggingface.co/yuviiitm/qwen2.5-coder-7b-rlvr-grpo-lora)

Trained for **200 steps** (**45 GRPO optimizer updates**, `group_size=4`, `grad_accum_steps=4`, `lora_r=16`, `lr=2e-5` with 10% linear warmup + cosine decay, `phase1_end=40`, `phase2_end=120`) and evaluated on all **46 held-out MBPP problems** (greedy decoding `temperature=0.0`, up to 3 self-correction turns):

| Metric | `Qwen2.5-Coder-7B` Base | RLVR Fine-Tuned (200 steps) | Delta |
| :--- | :--- | :--- | :--- |
| **Pass@1 (1st attempt)** | **71.7%** (33/46) | **69.6%** (32/46) | -2.1 pts (-1 problem) |
| **Pass@3 (multi-turn)** | **80.4%** (37/46) | **80.4%** (37/46) | **0.0 pts (preserved)** |
| **Self-Correction Lift** | **+8.7 pts** (+4 rescued) | **+10.9 pts** (+5 rescued) | **+2.2 pts (+1 rescued)** |
| **Easy Pass@3** | **84.2%** (32/38) | **86.8%** (33/38) | **+2.6 pts (+1 problem)** |
| **Medium Pass@3** | **62.5%** (5/8) | **50.0%** (4/8) | -12.5 pts (-1 problem) |
| **Turn-1 Format Compliance** | **100.0%** (46/46) | **100.0%** (46/46) | **100% preserved** |
| **Mean Final Reward** | **1.796** | **1.734** | -0.062 |

![Qwen2.5-Coder-7B Base vs. RLVR Evaluation](docs/linkedin_evaluation.png)

**Key Engineering Findings:**
1. **Zero Degradation & Bounded Drift:** Across 45 optimizer steps on a single 22 GB L4, Schulman k3 KL stayed tightly controlled (`0.0008 → 0.0234`) with zero mode collapse and `100%` format compliance retained.
2. **Stronger Multi-Turn Self-Correction:** Rescued failures on turns 2–3 increased from **+4 (+8.7 pts)** to **+5 (+10.9 pts)**, Easy Pass@3 climbed to **86.8%**, and Turn-1 `Indentation_Error` dropped (`3 → 2`).
3. **Why Overall Pass@3 Stayed Flat (The Real RLVR Lesson):** `Qwen2.5-Coder-7B-Instruct` already starts saturated at **80.4% Pass@3** on MBPP, so noise-aware DAPO appropriately skipped many 4/4-pass Easy batches (yielding 45 total optimizer updates). Unlocking a +5–15 pt Pass@1/Pass@3 lift on a 7B Coder model requires **harder, unsaturated benchmarks** (e.g., LiveCodeBench, CodeContests, APPS where base Pass@1 is 25–45%) and **500–2,000+ optimizer updates**.

---

### Earlier Runs (Kaggle T4, `Qwen2.5-1.5B-Instruct`, FP16)
* **Phase 6 Baseline (20 held-out MBPP):** Base `15.0%` (3/20) vs. RLVR `15.0%` (3/20) — proved KL-anchored stability with zero catastrophic forgetting.
* **Phase 7 Pipeline Audit (224 / 748 steps before cancellation):** Mean KL `0.0020` (max `0.0103`), Phase 1 `4.0%` / Phase 2 `5.4%` step solve rates. Auditing Phase 7 exposed two root-cause bugs — missing MBPP function signatures and swallowed test tracebacks — fixing both jumped 1.5B smoke-test solve rate from **4% → 67%** (4/6 steps) and unlocked the **80.4%** 7B L4 run above.

![RLVR Phase 7 Training Telemetry](docs/phase7_training_metrics.png)

---

## Repository Structure

```text
rlvr-project/
├── configs/                 # Ready-to-run YAML experiment presets (L4, A100, T4)
├── src/
│   ├── train_rlvr.py        # Multi-turn GRPO loop, YAML config, BF16/FP16, grad accum & telemetry
│   ├── grpo_trainer.py      # Optimizer, GradScaler, LR scheduler & KL controller
│   ├── eval_rlvr.py         # Pluggable benchmark eval (MBPP, HumanEval, APPS, JSONL)
│   ├── export_model.py      # Checkpoint export (LoRA/merged/GGUF) & auto HF Model Card CLI
│   ├── compare_evals.py     # Paired eval comparator (McNemar's chi2, diffs, Markdown & PNG)
│   ├── demo_app.py          # Interactive Gradio multi-turn playground & telemetry inspector
│   ├── mdp.py               # Multi-turn MDP orchestrator, batched Turn-1 rollouts & <think>-safe extractor
│   ├── sandbox_grader.py    # POSIX sandbox + real tracebacks + sys.settrace coverage
│   ├── rewards.py           # Configurable 8-tier scorecard, HeuristicPRM, noise-aware DAPO, damped GRPO
│   ├── data_loader.py       # MBPP/HumanEval/JSONL loaders, AST signatures & CurriculumScheduler
│   ├── config_loader.py     # YAML config parser with CLI override precedence
│   ├── telemetry.py         # Structured metrics.jsonl + optional W&B / TensorBoard logger
│   ├── problems.py          # Local problem bank (fallback/testing)
│   ├── hf_llm.py            # Single & left-padded batched generation wrapper
│   ├── fused_rmsnorm.py     # Triton fused RMSNorm kernel patch
│   ├── verify_kernel.py     # Triton RMSNorm verification script
│   ├── radix_cache.py       # Radix cache utility
│   ├── patch_unsloth.py     # Optional autograd patch for custom Triton RMSNorm
│   ├── setup_sandbox.sh     # Linux sandboxuser & /tmp/ai_workspace initialization
│   └── test_sandbox.py      # Sandbox security validation suite
├── tests/                   # Automated pytest suite (CPU, runs in GitHub Actions CI)
├── .github/                 # CI workflow + Issue/PR templates
├── colab_deploy/
│   └── rlvr_colab_pro.ipynb # 1-click Colab Pro A100/L4 notebook with Drive checkpointing
├── kaggle_deploy/           # Notebooks & API deployment scripts for Kaggle T4
├── eval_deploy/             # Evaluation notebook & Phase 6/8 results report
├── tools/
│   └── plot_metrics.py      # Training telemetry plotter
├── docs/                    # Architecture diagrams, evaluation charts & animation scripts
├── pyproject.toml           # Installable package & CLI entry points (rlvr-train, rlvr-eval)
├── requirements.txt         # Python dependencies
├── LICENSE                  # Apache 2.0
├── CONTRIBUTING.md          # Contribution & dev test guide
├── .env.example             # Environment variable template (no secrets committed)
└── .gitignore
```

---

## Quick Start

### Option 1 — 1-Click Google Colab Pro (L4 / A100, Recommended)
Open [`colab_deploy/rlvr_colab_pro.ipynb`](https://colab.research.google.com/github/yuviiitm26/rlvr-project/blob/iterations/colab_deploy/rlvr_colab_pro.ipynb), select **Runtime → Change runtime type → A100 or L4 GPU**, and run Cells **1 → 8**. Checkpoints, JSON evals, and charts persist automatically to Google Drive.

### Option 2 — Install & Run Locally (Linux + GPU)
```bash
git clone -b iterations https://github.com/yuviiitm26/rlvr-project.git
cd rlvr-project
pip install -e ".[train,dev]"
pytest  # Run CPU unit test suite (sandbox, rewards, MDP, masking, curriculum)
chmod +x src/setup_sandbox.sh && ./src/setup_sandbox.sh

# 1. Baseline evaluation (supports --benchmark mbpp | humaneval | both | jsonl)
rlvr-eval --benchmark mbpp --model_name unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit --lora_path base --output_json eval_base.json

# 2. Multi-Turn GRPO training using a YAML preset (CLI flags override YAML; optional --wandb / --tensorboard)
rlvr-train --config configs/qwen7b_l4.yaml --output_dir ./runs/l4_exp --wandb 2>&1 | tee training_logs.txt

# 3. Post-training evaluation (MBPP + HumanEval), paired diff & Model Card export
rlvr-eval --benchmark both --model_name unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit --lora_path ./runs/l4_exp/grpo_saved_lora --output_json eval_rlvr.json
rlvr-compare --before eval_base.json --after eval_rlvr.json --output_md comparison.md --output_png docs/eval_compare.png
rlvr-export --lora_path ./runs/l4_exp/grpo_saved_lora --output_dir ./export_hf --eval_before eval_base.json --eval_after eval_rlvr.json

# 4. Launch interactive Gradio playground (add --mock for zero-GPU demo on a laptop)
rlvr-demo --mock
```

---

## License & Contributing
Released under the [Apache 2.0 License](LICENSE). Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Roadmap
- [x] **Fix MBPP Prompt Signatures & Real Tracebacks**: AST signature extraction + full assertion/exception tracebacks for multi-turn debugging.
- [x] **Core GRPO Math & Stability**: Exact prefix-diff `-100` masking, on-policy PPO + Schulman k3 KL, noise-aware DAPO, `std_floor` damping, and 4-prompt gradient accumulation.
- [x] **Scale to 7B on Colab Pro (L4 / BF16)**: Completed full 200-step GRPO run + Before/After held-out evaluation on `Qwen2.5-Coder-7B-Instruct`.
- [x] **YAML Configs, Pluggable Benchmarks & Batched Rollouts**: Added `configs/*.yaml` presets, configurable 8-tier reward weights, HumanEval & JSONL dataset loaders, left-padded batched Turn-1 rollouts, and `metrics.jsonl` / W&B / TensorBoard telemetry.
- [x] **Competitive `stdio` Grading, APPS Benchmark & Ecosystem CLIs**: Added `PythonJailGrader.grade_stdio()`, `--benchmark apps`, `rlvr-export`, `rlvr-compare`, `rlvr-demo`, `CITATION.cff`, and `CHANGELOG.md`.
- [ ] **Large-Scale Competition Training Run**: Scale 7B/14B training to 500–2,000+ optimizer updates on APPS / LiveCodeBench on A100/H100 compute.
