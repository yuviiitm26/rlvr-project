"""
Checkpoint Export, Merging & Automated Hugging Face Model Card Generator (rlvr-export).

Supports:
  - Exporting QLoRA adapters, merged 16-bit/4-bit safetensors, or GGUF quantizations (via Unsloth)
  - Pushing exported weights + auto-generated Model Card (`README.md`) to Hugging Face Hub
  - Generating a Model Card directly on CPU (`--card_only`) from `eval_before.json` & `eval_after.json`
"""

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, Optional


def _load_json(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Evaluation JSON not found: {path}")
    return json.loads(p.read_text(encoding="utf-8"))


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.1f}%"


def _fmt_delta_pts(before: Optional[float], after: Optional[float]) -> str:
    if before is None or after is None:
        return "N/A"
    delta = (after - before) * 100.0
    sign = "+" if delta >= 0 else ""
    return f"{sign}{delta:.1f} pts"


def generate_model_card(
    base_model: str,
    repo_id: str,
    eval_before: Optional[Dict[str, Any]] = None,
    eval_after: Optional[Dict[str, Any]] = None,
    benchmark: str = "MBPP (held-out)",
    export_format: str = "lora",
) -> str:
    """
    Generate a Hugging Face Model Card (`README.md`) with YAML metadata and
    structured before/after evaluation tables. Runs purely on CPU.
    """
    lines = [
        "---",
        "language:",
        "- en",
        "license: apache-2.0",
        f"base_model: {base_model}",
        "tags:",
        "- rlvr",
        "- grpo",
        "- code-generation",
        "- self-correction",
        "- unsloth",
        f"- {export_format}",
        "---",
        "",
        f"# {repo_id}",
        "",
        f"Post-trained with **Multi-Turn GRPO (RLVR)** from [`{base_model}`](https://huggingface.co/{base_model}) "
        "using deterministic POSIX sandbox execution rewards (8-tier verifiable scorecard, `-100` environment token masking, "
        "noise-aware DAPO, and Schulman k3 KL anchoring).",
        "",
        f"- **Export Format:** `{export_format}`",
        f"- **Benchmark:** {benchmark}",
        "- **Framework:** [yuviiitm26/rlvr-project](https://github.com/yuviiitm26/rlvr-project)",
        "",
    ]

    if eval_before or eval_after:
        b = eval_before or {}
        a = eval_after or {}
        lines.extend(
            [
                "## Evaluation Summary",
                "",
                "| Metric | Base Model | RLVR Fine-Tuned | Delta |",
                "| :--- | :--- | :--- | :--- |",
                f"| **Pass@1 (1st attempt)** | {_fmt_pct(b.get('pass_at_1'))} | {_fmt_pct(a.get('pass_at_1'))} | {_fmt_delta_pts(b.get('pass_at_1'), a.get('pass_at_1'))} |",
                f"| **Pass@K (multi-turn)** | {_fmt_pct(b.get('pass_at_k'))} | {_fmt_pct(a.get('pass_at_k'))} | {_fmt_delta_pts(b.get('pass_at_k'), a.get('pass_at_k'))} |",
                f"| **Self-Correction Lift** | {_fmt_pct(b.get('self_correction_lift'))} | {_fmt_pct(a.get('self_correction_lift'))} | {_fmt_delta_pts(b.get('self_correction_lift'), a.get('self_correction_lift'))} |",
                f"| **Turn-1 Format Compliance** | {_fmt_pct(b.get('format_compliance_t1'))} | {_fmt_pct(a.get('format_compliance_t1'))} | {_fmt_delta_pts(b.get('format_compliance_t1'), a.get('format_compliance_t1'))} |",
                f"| **Mean Final Reward** | {b.get('mean_final_reward', 'N/A')} | {a.get('mean_final_reward', 'N/A')} | N/A |",
                "",
            ]
        )

    lines.extend(
        [
            "## Quick Start",
            "",
            "```python",
            "from unsloth import FastLanguageModel",
            "",
            f'model, tokenizer = FastLanguageModel.from_pretrained("{repo_id}", max_seq_length=4096, load_in_4bit=True)',
            "FastLanguageModel.for_inference(model)",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export RLVR checkpoints and generate Hugging Face Model Cards.")
    parser.add_argument("--lora_path", type=str, required=True, help="Path to trained LoRA checkpoint directory.")
    parser.add_argument("--output_dir", type=str, required=True, help="Local directory to write exported artifacts.")
    parser.add_argument(
        "--base_model",
        type=str,
        default="unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit",
        help="Base model ID for Model Card metadata.",
    )
    parser.add_argument(
        "--export_format",
        type=str,
        default="lora",
        choices=["lora", "merged_16bit", "merged_4bit", "gguf"],
        help="Export artifact format (default: lora).",
    )
    parser.add_argument(
        "--quantization",
        type=str,
        default="q4_k_m",
        help="GGUF quantization method when --export_format=gguf (default: q4_k_m).",
    )
    parser.add_argument("--max_seq_length", type=int, default=4096, help="Max sequence length when loading for merge.")
    parser.add_argument("--push_to_hub", type=str, default=None, help="Optional HF repo ID (e.g. user/my-rlvr-model).")
    parser.add_argument("--eval_before", type=str, default=None, help="Optional baseline eval JSON for Model Card.")
    parser.add_argument("--eval_after", type=str, default=None, help="Optional post-training eval JSON for Model Card.")
    parser.add_argument("--benchmark", type=str, default="MBPP (held-out)", help="Benchmark label for Model Card.")
    parser.add_argument("--card_only", action="store_true", help="Only generate README.md Model Card (no GPU needed).")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_before = _load_json(args.eval_before)
    eval_after = _load_json(args.eval_after)
    repo_label = args.push_to_hub or out_dir.name

    card_md = generate_model_card(
        base_model=args.base_model,
        repo_id=repo_label,
        eval_before=eval_before,
        eval_after=eval_after,
        benchmark=args.benchmark,
        export_format=args.export_format,
    )
    card_path = out_dir / "README.md"
    card_path.write_text(card_md, encoding="utf-8")
    print(f"[Export] Generated Model Card at: {card_path}")

    if args.card_only:
        return

    lora_dir = Path(args.lora_path)
    if not lora_dir.exists():
        raise FileNotFoundError(f"--lora_path not found: {args.lora_path}")

    if args.export_format == "lora":
        for item in lora_dir.iterdir():
            if item.is_file() and item.name != "README.md":
                shutil.copy2(item, out_dir / item.name)
        print(f"[Export] Copied LoRA adapter files to: {out_dir}")
    else:
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(lora_dir),
            max_seq_length=args.max_seq_length,
            load_in_4bit=True,
        )
        if args.export_format in ("merged_16bit", "merged_4bit"):
            model.save_pretrained_merged(str(out_dir), tokenizer, save_method=args.export_format)
            print(f"[Export] Saved {args.export_format} weights to: {out_dir}")
        elif args.export_format == "gguf":
            model.save_pretrained_gguf(str(out_dir), tokenizer, quantization_method=args.quantization)
            print(f"[Export] Saved GGUF ({args.quantization}) to: {out_dir}")

    if args.push_to_hub:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN")
        api = HfApi(token=token)
        api.create_repo(repo_id=args.push_to_hub, exist_ok=True)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=args.push_to_hub,
            commit_message=f"Upload RLVR {args.export_format} checkpoint & Model Card",
        )
        print(f"[Export] Uploaded to https://huggingface.co/{args.push_to_hub}")


if __name__ == "__main__":
    main()
