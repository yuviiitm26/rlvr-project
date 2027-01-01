# Contributing to RLVR Framework

Thank you for your interest in contributing! This project aims to be a clean, hackable, open-source reference for **Multi-Turn RLVR (GRPO)** post-training on single-GPU hardware.

## Getting Started

1. Fork the repository and clone your fork:
   ```bash
   git clone https://github.com/<your-username>/rlvr-project.git
   cd rlvr-project
   ```
2. Install the package and dev dependencies:
   ```bash
   pip install -e ".[dev]"
   ```
   *(For GPU training on Linux/Colab, also install `pip install -e ".[train]"`.)*
3. Run the CPU test suite (no GPU required):
   ```bash
   pytest
   ```

## Branch & PR Guidelines

* `main` is protected — please open a Pull Request targeting `iterations` (or `main` for release/security fixes).
* Keep PRs focused on a single feature, benchmark, or bug fix.
* Add unit tests in `tests/` for any changes to `sandbox_grader.py`, `rewards.py`, `mdp.py`, `data_loader.py`, or trajectory masking.
* **Never commit credentials, `.env` files, or API tokens.** Use environment variables (see `.env.example`).

## High-Impact Ideas for Contributors

* **New Benchmarks:** HumanEval (`openai/openai_humaneval`), LiveCodeBench, or custom JSONL dataset adapters in `src/data_loader.py`.
* **Faster Rollouts:** Batched Turn-1 generation or optional vLLM backend in `src/hf_llm.py`.
* **Reward & RL Experiments:** YAML-configurable reward weights, Dr. GRPO ablations, or neural PRM integration.
* **Observability:** Optional `--wandb` / TensorBoard metric logging.
