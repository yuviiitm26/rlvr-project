# RLVR Evaluation Results (Phase 8 — `Qwen2.5-Coder-7B` & Phase 6 — `Qwen2.5-1.5B`)

This report documents our held-out evaluation of the Multi-Turn RLVR (GRPO) post-training pipeline before and after fine-tuning, using identical prompts, decoding settings, and sandbox grading for every pair.

---

## Phase 8 — `Qwen2.5-Coder-7B-Instruct` (Colab Pro NVIDIA L4, BF16)

* **Base Model:** `unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit`
* **Fine-Tuned Adapters:** [`yuviiitm/qwen2.5-coder-7b-rlvr-grpo-lora`](https://huggingface.co/yuviiitm/qwen2.5-coder-7b-rlvr-grpo-lora) (`r=16`, `lora_alpha=16`, BF16)
* **Training Setup:** 200 curriculum steps (45 GRPO optimizer updates, `group_size=4`, `grad_accum_steps=4`, `lr=2e-5` with 10% linear warmup + cosine decay, Schulman k3 KL `beta=0.04`)
* **Evaluation Protocol:**
  * **Dataset:** 46 strictly held-out problems from `google-research-datasets/mbpp` (`sanitized`, indices 374–419 — never seen during training)
  * **Decoding:** Deterministic greedy (`temperature=0.0`, `max_new_tokens=1024`, `max_seq_length=4096`)
  * **Environment:** Hardened POSIX sandbox (`setuid/setgid`, `setrlimit`, timeout `5s`) with real assertion/exception tracebacks
  * **Turns:** Up to 3 self-correction turns per problem
  * **Raw Telemetry JSONs:** `eval_base.json` and `eval_rlvr.json` published in [`yuviiitm/qwen2.5-coder-7b-rlvr-grpo-lora`](https://huggingface.co/yuviiitm/qwen2.5-coder-7b-rlvr-grpo-lora)

### Overall Before vs. After Results

| Metric | Base Model (`7B`) | RLVR Fine-Tuned (200 steps) | Delta |
| :--- | :--- | :--- | :--- |
| **Pass@1 (1st attempt)** | **71.7%** (33/46) | **69.6%** (32/46) | -2.1 pts (-1 problem) |
| **Pass@3 (multi-turn)** | **80.4%** (37/46) | **80.4%** (37/46) | **0.0 pts (preserved)** |
| **Self-Correction Lift (Turns 2–3)** | **+8.7 pts** (+4 rescued) | **+10.9 pts** (+5 rescued) | **+2.2 pts (+1 rescued)** |
| **Turn-1 Format Compliance** | **100.0%** (46/46) | **100.0%** (46/46) | **0.0 pts (100% preserved)** |
| **Mean Final Reward (8-tier)** | **1.796** | **1.734** | -0.062 |
| **Avg Turns (solved problems)** | **1.11** | **1.14** | +0.03 |

### Breakdown by Difficulty

| Difficulty | Count | Base Pass@1 | RLVR Pass@1 | Base Pass@3 | RLVR Pass@3 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Easy** | 38 | 28/38 (73.7%) | 28/38 (73.7%) | 32/38 (84.2%) | **33/38 (86.8%)** |
| **Medium** | 8 | 5/8 (62.5%) | 4/8 (50.0%) | 5/8 (62.5%) | 4/8 (50.0%) |

### Turn-1 Failure Error Taxonomy (Before vs. After)

| Error Type | Base Model (13 Turn-1 fails) | RLVR Fine-Tuned (14 Turn-1 fails) |
| :--- | :--- | :--- |
| `Assertion_Failure` | 7 | 8 |
| `Indentation_Error` | 3 | **2** |
| `Name_Error` | 1 | 2 |
| `Type_Error` | 1 | 1 |
| `Runtime_Crash` | 1 | 1 |

### Analysis & Takeaways
1. **Stable KL-Anchored 7B Post-Training:** Over 200 steps (45 GRPO updates), Schulman k3 KL remained tightly bounded (`0.0008 → 0.0234`) with zero catastrophic forgetting (`80.4%` Pass@3 and `100%` format compliance fully preserved).
2. **Multi-Turn Self-Correction Improved:** The fine-tuned adapters rescued **+5 problems (+10.9 pts)** on Turns 2–3 vs. **+4 (+8.7 pts)** for the base model, lifting Easy Pass@3 from `84.2%` to `86.8%` and reducing Turn-1 `Indentation_Error`s (`3 → 2`).
3. **Why Overall Pass@3 Stayed Flat (Honest Diagnosis):**
   * On a 46-problem split, 1 problem equals `2.17` percentage points — so a ±1-problem shift is within statistical noise.
   * `Qwen2.5-Coder-7B-Instruct` already starts saturated at `80.4%` Pass@3 on MBPP, causing noise-aware DAPO to skip many 4/4-pass Easy batches (leaving only 45 total optimizer updates).
   * Driving a statistically significant +5–15 pt accuracy lift on a 7B coding model requires **harder, unsaturated benchmarks** (e.g., LiveCodeBench, CodeContests, HumanEval+) and **500–2,000+ optimizer updates**.

---

## Phase 6 — `Qwen2.5-1.5B-Instruct` Baseline Pipeline (Kaggle T4, FP16)

Earlier baseline evaluation on 20 held-out MBPP problems (greedy decoding, `temperature=0.0`, up to 3 turns) prior to the AST signature fix and traceback upgrades:

| Model Setup | Held-Out Pass Rate (20 MBPP) |
| :--- | :--- |
| **Qwen2.5-1.5B-Instruct (Base)** | **15.0%** (3/20 solved) |
| **RLVR Fine-Tuned (Phase 5, 2 epochs)** | **15.0%** (3/20 solved) |

* **Key Takeaway:** Confirmed zero catastrophic forgetting under KL-anchored GRPO on a 1.5B model and motivated the Phase 7/8 upgrades (AST function signatures, real sandbox tracebacks, prefix-diff `-100` masking, and scaling to `Qwen2.5-Coder-7B`).
