"""Unit tests for Tier 3 features: stdio grading, APPS loader, rlvr-export, rlvr-compare, and rlvr-demo."""

import json
from pathlib import Path

from compare_evals import compute_paired_comparison, format_markdown_report
from data_loader import format_apps_problem, load_benchmark
from demo_app import DemoMockLLM, run_playground_episode, summarize_metrics_jsonl
from export_model import generate_model_card, main as export_main
from mdp import MultiTurnMDP
from sandbox_grader import PythonJailGrader


def test_stdio_grader_pass_fail_and_partial_credit(tmp_path):
    grader = PythonJailGrader(use_sandbox=False, workspace=str(tmp_path))
    io_tests = [
        {"input": "2 3\n", "output": "5\n"},
        {"input": "10 20\n", "output": "30\n"},
    ]

    good_prog = "a, b = map(int, input().split())\nprint(a + b)\n"
    res_pass = grader.grade(good_prog, io_tests=io_tests)
    assert res_pass.passed is True
    assert res_pass.tests_passed == 2 and res_pass.total_tests == 2

    partial_prog = "a, b = map(int, input().split())\nprint(5 if a == 2 else 0)\n"
    res_partial = grader.grade(partial_prog, io_tests=io_tests)
    assert res_partial.passed is False
    assert res_partial.tests_passed == 1 and res_partial.total_tests == 2
    assert "Expected:" in res_partial.formatted_feedback and "Got:" in res_partial.formatted_feedback

    syntax_bad = "a, b = map(int, input().split(\n"
    res_syn = grader.grade(syntax_bad, io_tests=io_tests)
    assert res_syn.passed is False
    assert res_syn.error_type == "Syntax_Error"


def test_apps_formatter_stdio_and_call_based(tmp_path):
    stdio_row = {
        "problem_id": 42,
        "difficulty": "competition",
        "question": "Given two integers, print their product.",
        "input_output": json.dumps({"inputs": ["2 3\n", "4 5\n"], "outputs": ["6\n", "20\n"]}),
    }
    p_stdio = format_apps_problem(stdio_row)
    assert p_stdio is not None
    assert p_stdio["id"] == "apps_42"
    assert p_stdio["difficulty"] == "hard"
    assert len(p_stdio["io_tests"]) == 2
    assert p_stdio["test_code"] == ""

    call_row = {
        "problem_id": 7,
        "difficulty": "introductory",
        "question": "Return a + b.",
        "input_output": json.dumps({"fn_name": "add_two", "inputs": [[1, 2], [3, 4]], "outputs": [3, 7]}),
    }
    p_call = format_apps_problem(call_row)
    assert p_call is not None
    assert p_call["difficulty"] == "easy"
    assert "assert add_two(1, 2) == 3" in p_call["test_code"]

    # Also verify JSONL loader supports io_tests
    jl = tmp_path / "io_bench.jsonl"
    jl.write_text(
        json.dumps({"id": "io1", "description": "Echo int.", "io_tests": [{"input": "9\n", "output": "9\n"}]}) + "\n",
        encoding="utf-8",
    )
    _, eval_p = load_benchmark("jsonl", dataset_path=str(jl), train_ratio=0.0)
    assert len(eval_p) == 1 and eval_p[0]["io_tests"][0]["output"] == "9\n"


def test_mdp_multiturn_stdio_self_correction(tmp_path):
    class StdioSelfCorrectLLM:
        def __init__(self):
            self.calls = 0

        def generate(self, messages, force_prefix=None):
            self.calls += 1
            if self.calls == 1:
                return "<think>Try adding.</think>\n```python\na, b = map(int, input().split())\nprint(a + b)\n```"
            assert "Wrong Output" in messages[-1]["content"]
            return "<think>Fix to multiply.</think>\n```python\na, b = map(int, input().split())\nprint(a * b)\n```"

    grader = PythonJailGrader(use_sandbox=False, workspace=str(tmp_path))
    mdp = MultiTurnMDP(grader=grader, llm=StdioSelfCorrectLLM(), max_turns=3)
    traj = mdp.run_episode(
        {
            "id": "apps_mul",
            "description": "Read two ints and print product.",
            "test_code": "",
            "io_tests": [{"input": "3 4\n", "output": "12\n"}],
        }
    )
    assert traj.solved is True
    assert traj.num_turns == 2


def test_export_model_card_generation(tmp_path):
    before_path = tmp_path / "before.json"
    after_path = tmp_path / "after.json"
    before_data = {"pass_at_1": 0.70, "pass_at_k": 0.80, "self_correction_lift": 0.10, "format_compliance_t1": 1.0, "mean_final_reward": 1.75}
    after_data = {"pass_at_1": 0.75, "pass_at_k": 0.85, "self_correction_lift": 0.10, "format_compliance_t1": 1.0, "mean_final_reward": 1.90}
    before_path.write_text(json.dumps(before_data), encoding="utf-8")
    after_path.write_text(json.dumps(after_data), encoding="utf-8")

    out_dir = tmp_path / "hf_export"
    export_main(
        [
            "--lora_path", str(tmp_path),
            "--output_dir", str(out_dir),
            "--base_model", "unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit",
            "--push_to_hub", "demo-user/rlvr-test",
            "--eval_before", str(before_path),
            "--eval_after", str(after_path),
            "--card_only",
        ]
    )

    card = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "base_model: unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit" in card
    assert "+5.0 pts" in card
    assert "demo-user/rlvr-test" in card


def test_compare_evals_paired_mcnemar_and_markdown():
    before = {
        "pass_at_1": 0.5,
        "pass_at_k": 0.5,
        "self_correction_lift": 0.0,
        "format_compliance_t1": 1.0,
        "mean_final_reward": 1.1,
        "records": [
            {"id": "p1", "solved": True},
            {"id": "p2", "solved": False},
            {"id": "p3", "solved": False},
            {"id": "p4", "solved": True},
        ],
    }
    after = {
        "pass_at_1": 0.75,
        "pass_at_k": 0.75,
        "self_correction_lift": 0.0,
        "format_compliance_t1": 1.0,
        "mean_final_reward": 1.6,
        "records": [
            {"id": "p1", "solved": True},
            {"id": "p2", "solved": True},
            {"id": "p3", "solved": True},
            {"id": "p4", "solved": False},
        ],
    }
    paired = compute_paired_comparison(before, after)
    assert paired["both_pass"] == ["p1"]
    assert paired["gained"] == ["p2", "p3"]
    assert paired["regressed"] == ["p4"]
    assert paired["both_fail"] == []
    assert paired["mcnemar_chi2"] == 0.0  # (|2-1| - 1)^2 / 3 = 0

    md = format_markdown_report(before, after, "Base-7B", "RLVR-7B")
    assert "Base-7B vs. RLVR-7B" in md
    assert "+25.0 pts" in md
    assert "p2, p3" in md


def test_demo_playground_and_metrics_summary(tmp_path):
    res = run_playground_episode(
        description="Write solve(nums) returning the sum of nums.",
        test_code="assert solve([1, 2, 3]) == 6\nassert solve([]) == 0",
        llm=DemoMockLLM(),
        max_turns=3,
        use_sandbox=False,
    )
    assert res["solved"] is True
    assert res["num_turns"] == 2
    assert "Turn 1" in res["markdown"] and "Turn 2" in res["markdown"]

    mfile = tmp_path / "metrics.jsonl"
    mfile.write_text(
        json.dumps({"step": 1, "reward/mean": 1.2, "rollout/solve_rate": 0.5}) + "\n"
        + json.dumps({"step": 2, "reward/mean": 1.8, "rollout/solve_rate": 1.0}) + "\n"
        + json.dumps({"step": 2, "grpo/kl": 0.015, "grpo/loss": -0.02}) + "\n",
        encoding="utf-8",
    )
    summary = summarize_metrics_jsonl(str(mfile))
    assert summary["total_logged_steps"] == 2
    assert summary["optimizer_steps"] == 1
    assert summary["mean_reward"] == 1.5
    assert summary["max_kl"] == 0.015
