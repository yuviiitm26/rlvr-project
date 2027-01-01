# Experiments & R&D Prototypes

This directory holds optional research prototypes and manual diagnostic scripts that are kept separate from the core `src/` package:

- **`fused_rmsnorm.py` / `patch_unsloth.py` / `verify_kernel.py`**: Custom Triton fused RMSNorm kernel and optional Unsloth autograd monkey-patch (enabled via `rlvr-train --use_custom_rmsnorm`).
- **`radix_cache.py`**: Prefix KV-cache prototype explored for multi-turn rollout acceleration.
- **`problems.py`**: Small offline Python problem bank used for early smoke testing before HuggingFace dataset integration.
- **`test_sandbox.py`**: Manual Linux privilege-drop & resource-limit security validation script (run on Linux/Colab/Kaggle with `python experiments/test_sandbox.py`).
