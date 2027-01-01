"""
Interactive Gradio Demo & Trajectory Inspector for RLVR (rlvr-demo).

Features:
  1. Live Multi-Turn Playground: Run any Python problem + assertions through the
     MultiTurnMDP and inspect Turn 1 -> Turn K reasoning, sandbox tracebacks,
     self-correction, and 8-tier verifiable rewards. Includes a zero-GPU `--mock`
     mode so anyone can explore the self-correction loop locally on a laptop.
  2. Telemetry & Eval Inspector: Summarize any `metrics.jsonl` training log or
     `eval_*.json` evaluation report.

Optional dependency:
  pip install "rlvr-framework[demo]"   # installs gradio>=4.0
"""

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from mdp import MultiTurnMDP, Trajectory
from rewards import RewardConfig
from sandbox_grader import PythonJailGrader


class DemoMockLLM:
    """
    Deterministic zero-GPU mock LLM that demonstrates multi-turn self-correction:
      - Turn 1: Intentionally introduces a subtle bug so the user sees a real sandbox traceback.
      - Turn 2: Reads the traceback and produces a clean passing solution.
    """

    def __init__(self, buggy_code: Optional[str] = None, fixed_code: Optional[str] = None):
        self.buggy_code = buggy_code or "def solve(nums):\n    return sum(nums) - 1  # off-by-one bug"
        self.fixed_code = fixed_code or "def solve(nums):\n    return sum(nums)"
        self._turn = 0

    def generate(self, messages: List[Dict[str, str]], force_prefix: str = None) -> str:
        self._turn += 1
        if self._turn == 1:
            return (
                "<think>\nLet me write an initial implementation and test it.\n"
                "```python\nassert solve([1, 2]) == 3\n```\n</think>\n"
                f"```python\n{self.buggy_code}\n```"
            )
        return (
            "<think>\nThe sandbox reported an AssertionError from my off-by-one bug. "
            "Removing `- 1` fixes the logic and handles empty lists cleanly.\n"
            "```python\nassert solve([1, 2, 3]) == 6\nassert solve([]) == 0\n```\n</think>\n"
            f"```python\n{self.fixed_code}\n```"
        )


def run_playground_episode(
    description: str,
    test_code: str,
    llm: Any,
    max_turns: int = 3,
    use_sandbox: bool = False,
) -> Dict[str, Any]:
    """Run a single multi-turn RLVR episode and return a structured UI-friendly dict."""
    with tempfile.TemporaryDirectory() as tmpdir:
        grader = PythonJailGrader(use_sandbox=use_sandbox, workspace=tmpdir)
        mdp = MultiTurnMDP(
            grader=grader,
            llm=llm,
            max_turns=max_turns,
            reward_config=RewardConfig(),
        )
        traj: Trajectory = mdp.run_episode(
            {
                "id": "playground_task",
                "description": description,
                "test_code": test_code,
            }
        )

    turns_md = []
    for t in traj.turns:
        status = "✅ PASSED" if t.execution_result.passed else f"❌ FAILED ({t.execution_result.error_type})"
        turns_md.append(
            f"### Turn {t.turn_number} — {status} | Reward: `{t.reward:.3f}`\n"
            f"**Extracted Code:**\n```python\n{t.extracted_code}\n```\n"
            f"**Sandbox Feedback:**\n```text\n{t.execution_result.formatted_feedback}\n```"
        )

    return {
        "solved": traj.solved,
        "num_turns": traj.num_turns,
        "final_reward": round(traj.final_reward, 4),
        "markdown": "\n\n---\n\n".join(turns_md),
    }


def summarize_metrics_jsonl(jsonl_path: str) -> Dict[str, Any]:
    """Parse a TelemetryLogger `metrics.jsonl` file into a concise summary dict."""
    p = Path(jsonl_path)
    if not p.exists():
        raise FileNotFoundError(f"metrics.jsonl not found: {jsonl_path}")

    rollout_rewards: List[float] = []
    solve_rates: List[float] = []
    kl_vals: List[float] = []
    opt_steps = 0
    total_steps = 0

    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if "reward/mean" in rec:
            total_steps += 1
            rollout_rewards.append(float(rec["reward/mean"]))
        if "rollout/solve_rate" in rec:
            solve_rates.append(float(rec["rollout/solve_rate"]))
        if "grpo/kl" in rec:
            opt_steps += 1
            kl_vals.append(float(rec["grpo/kl"]))

    return {
        "total_logged_steps": total_steps,
        "optimizer_steps": opt_steps,
        "mean_reward": round(sum(rollout_rewards) / len(rollout_rewards), 4) if rollout_rewards else 0.0,
        "mean_solve_rate": round(sum(solve_rates) / len(solve_rates), 4) if solve_rates else 0.0,
        "mean_kl": round(sum(kl_vals) / len(kl_vals), 6) if kl_vals else 0.0,
        "max_kl": round(max(kl_vals), 6) if kl_vals else 0.0,
    }


def launch_gradio(model_path: Optional[str] = None, mock: bool = True, port: int = 7860, share: bool = False) -> None:
    """Launch the interactive Gradio web UI."""
    try:
        import gradio as gr  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Gradio is required for rlvr-demo. Install it with: pip install gradio"
        ) from exc

    loaded_llm = None
    if not mock and model_path:
        from unsloth import FastLanguageModel
        from hf_llm import HuggingFaceLLM

        model, tokenizer = FastLanguageModel.from_pretrained(model_path, max_seq_length=4096, load_in_4bit=True)
        FastLanguageModel.for_inference(model)
        loaded_llm = HuggingFaceLLM(model=model, tokenizer=tokenizer, temperature=0.0, max_new_tokens=1024)

    def _on_run(desc: str, tests: str, max_turns: int):
        llm = DemoMockLLM() if (mock or loaded_llm is None) else loaded_llm
        res = run_playground_episode(desc, tests, llm=llm, max_turns=int(max_turns), use_sandbox=False)
        header = (
            f"**Outcome:** {'✅ SOLVED' if res['solved'] else '❌ FAILED'} | "
            f"**Turns:** {res['num_turns']} | **Final Reward:** `{res['final_reward']}`\n\n"
        )
        return header + res["markdown"]

    def _on_inspect(file_obj):
        if file_obj is None:
            return "Upload a `metrics.jsonl` or `eval_*.json` file to inspect."
        path = Path(file_obj.name)
        if path.suffix == ".jsonl":
            return json.dumps(summarize_metrics_jsonl(str(path)), indent=2)
        data = json.loads(path.read_text(encoding="utf-8"))
        summary = {k: v for k, v in data.items() if k != "records"}
        return json.dumps(summary, indent=2)

    with gr.Blocks(title="RLVR Multi-Turn Playground & Inspector") as demo:
        gr.Markdown("# RLVR: Multi-Turn Self-Correction Playground & Telemetry Inspector")
        with gr.Tab("Live Multi-Turn Playground"):
            desc_in = gr.Textbox(
                label="Problem Description",
                value="Write a function `solve(nums)` that returns the sum of a list of integers.",
                lines=3,
            )
            tests_in = gr.Textbox(
                label="Python Unit Test Assertions",
                value="assert solve([1, 2, 3]) == 6\nassert solve([]) == 0",
                lines=4,
            )
            turns_in = gr.Slider(1, 5, value=3, step=1, label="Max Self-Correction Turns")
            run_btn = gr.Button("Run Multi-Turn RLVR Episode", variant="primary")
            out_md = gr.Markdown(label="Episode Trajectory")
            run_btn.click(_on_run, inputs=[desc_in, tests_in, turns_in], outputs=[out_md])

        with gr.Tab("Telemetry & Eval Inspector"):
            file_in = gr.File(label="Upload metrics.jsonl or eval_*.json")
            inspect_out = gr.Code(language="json", label="Summary")
            file_in.change(_on_inspect, inputs=[file_in], outputs=[inspect_out])

    demo.launch(server_port=port, share=share)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch interactive RLVR Gradio playground & inspector.")
    parser.add_argument("--model_path", type=str, default=None, help="LoRA or HF model path (omit with --mock).")
    parser.add_argument("--mock", action="store_true", help="Run in zero-GPU mock self-correction demo mode.")
    parser.add_argument("--port", type=int, default=7860, help="Server port (default: 7860).")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    launch_gradio(model_path=args.model_path, mock=(args.mock or not args.model_path), port=args.port, share=args.share)


if __name__ == "__main__":
    main()
