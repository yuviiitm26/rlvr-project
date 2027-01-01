# Changelog

All notable changes to `rlvr-project` are documented in this file.

## [0.3.0] — Tier 2 & Tier 3 Open-Source Platform Release (`iterations`)

### Added
- **Competitive Programming (`stdio`) Grading & APPS Benchmark**:
  - `PythonJailGrader.grade_stdio()` executes standalone `stdin`/`stdout` programs against `{"input", "output"}` test cases with full timeout, syntax/runtime classification, and first-failure diff feedback.
  - Added `--benchmark apps` (`codeparrot/apps`) with introductory/interview/competition difficulty mapping, plus `io_tests` support in custom JSONL datasets.
- **YAML Experiment Configs & Configurable 8-Tier Rewards**:
  - Added `configs/qwen7b_l4.yaml`, `configs/qwen7b_a100.yaml`, and `configs/qwen1.5b_t4.yaml` with `src/config_loader.py` (CLI flags override YAML values).
  - Exposed all 8 reward tier weights + `binary_only` in `RewardConfig.from_dict()`.
- **Pluggable Benchmarks & Batched Turn-1 Rollouts**:
  - Added `--benchmark mbpp | humaneval | apps | both | jsonl` and `--dataset_path` across `train_rlvr.py` and `eval_rlvr.py`.
  - Added left-padded `HuggingFaceLLM.generate_batch()` and `MultiTurnMDP.run_episodes_batch()` so Turn 1 runs in one batched forward pass and only failures retry on Turns 2–3.
- **Experiment Telemetry (`src/telemetry.py`)**:
  - Always writes structured `metrics.jsonl`, with optional `--wandb` and `--tensorboard` streaming.
- **Export, Comparison & Interactive Demo CLIs**:
  - `rlvr-export` (`src/export_model.py`): Export LoRA, merged 16-bit/4-bit, or GGUF weights to local disk or Hugging Face Hub, with automated Model Card generation (`--card_only` supported on CPU).
  - `rlvr-compare` (`src/compare_evals.py`): Paired evaluation comparison with Fail→Pass / Pass→Fail problem diffs, continuity-corrected McNemar's $\chi^2$, Markdown reports, and grouped bar charts.
  - `rlvr-demo` (`src/demo_app.py`): Interactive Gradio multi-turn playground (including zero-GPU `--mock` mode) and telemetry/eval JSON inspector.
- **Research & Packaging**: Added `CITATION.cff`, `CHANGELOG.md`, and expanded CPU unit test suite to 24+ tests.

## [0.2.0] — Tier 1 Open-Source & Phase 8 7B L4 Release (`iterations`)

### Added
- Completed 200-step `Qwen2.5-Coder-7B-Instruct` GRPO run on Colab Pro NVIDIA L4 (BF16) and published adapters to Hugging Face (`yuviiitm/qwen2.5-coder-7b-rlvr-grpo-lora`).
- Fixed 10 critical/high RL bugs: exact prefix-diff `-100` masking, real sandbox tracebacks, on-policy PPO + Schulman k3 KL, `<think>`-safe `_extract_code`, leak-free AST function signatures, noise-aware DAPO + `std_floor=0.1` damping, and 4-prompt gradient accumulation.
- Added Apache 2.0 `LICENSE`, `pyproject.toml` (`rlvr-train`, `rlvr-eval`), `CONTRIBUTING.md`, Issue/PR templates, GitHub Actions CI workflow, and 12 core CPU unit tests.

## [0.1.0] — Security-Hardened Baseline (`main`)

### Added
- Initial Multi-Turn RLVR framework with POSIX `preexec_fn` sandbox (`setuid`/`setgid`/`setrlimit`), 8-tier dense reward engine, and Phase 6 Kaggle T4 baseline.
- Removed all hardcoded credentials, added `.gitignore` and `.env.example`, and enabled branch protection on `main`.
