"""Unit tests for Tier 2 features: YAML configs, configurable rewards, HumanEval/JSONL, batched rollouts, and telemetry."""

import argparse
import json
from pathlib import Path

from config_loader import apply_config_to_args, load_yaml_config
from data_loader import format_humaneval_problem, load_benchmark
from mdp import MultiTurnMDP
from rewards import RewardConfig, composite_reward
from sandbox_grader import ExecutionResult, PythonJailGrader
from telemetry import TelemetryLogger


def _make_exec_result(passed: bool = True, elapsed: float = 0.05) -> ExecutionResult:
    return ExecutionResult(
        stdout="",
        stderr="",
        return_code=0 if passed else 1,
        timed_out=False,
        elapsed_seconds=elapsed,
        passed=passed,
        reward=1.0 if passed else 0.0,
        formatted_feedback="[PASS]" if passed else "[FAIL]",
        error_type="" if passed else "Assertion_Failure",
        raw_code="def add(a, b):\n    return a + b\n",
        error_line=-1,
        tests_passed=2 if passed else 0,
        total_tests=2,
    )


def test_reward_config_from_dict_and_binary_only():
    cfg = RewardConfig.from_dict(
        {
            "format_reward_weight": 0.4,
            "speed_reward_fast": 0.8,
            "unknown_future_key": 999,
        }
    )
    assert cfg.format_reward_weight == 0.4
    assert cfg.speed_reward_fast == 0.8

    binary_cfg = RewardConfig.from_dict({"binary_only": True})
    r_pass = composite_reward(_make_exec_result(passed=True), turn=2, response="```python\npass\n```", config=binary_cfg)
    r_fail = composite_reward(_make_exec_result(passed=False), turn=1, response="```python\npass\n```", config=binary_cfg)
    assert r_pass == 1.0
    assert r_fail == 0.0

    # Verify custom tier weights change dense reward
    r_default = composite_reward(_make_exec_result(passed=True), turn=1, response="<think>ok</think>\n```python\npass\n```", config=RewardConfig())
    r_custom = composite_reward(_make_exec_result(passed=True), turn=1, response="<think>ok</think>\n```python\npass\n```", config=cfg)
    assert r_custom > r_default


def test_apply_config_to_args_precedence():
    args = argparse.Namespace(
        model_name="default-model",
        lr=5e-5,
        group_size=4,
        batch_rollouts=True,
        reward_weights=None,
    )
    cfg = {
        "model": {"model_name": "yaml-model"},
        "training": {"lr": 2e-5, "group_size": 8, "batch_rollouts": False},
        "reward": {"binary_only": True},
    }
    # Simulate user explicitly passing --lr on CLI
    apply_config_to_args(args, cfg, cli_provided={"lr"})

    assert args.model_name == "yaml-model"
    assert args.lr == 5e-5  # CLI override preserved
    assert args.group_size == 8
    assert args.batch_rollouts is False
    assert args.reward_weights == {"binary_only": True}

    # If PyYAML is installed locally, verify real preset file loads cleanly
    try:
        import yaml  # noqa: F401
    except ImportError:
        return

    preset_path = Path(__file__).resolve().parents[1] / "configs" / "qwen7b_l4.yaml"
    loaded = load_yaml_config(str(preset_path))
    assert "model" in loaded and "training" in loaded


def test_humaneval_formatting_and_multiline_grader(tmp_path):
    sample = {
        "task_id": "HumanEval/0",
        "prompt": "def has_close(nums, thresh):\n    \"\"\"Return True if any two numbers are closer than thresh.\"\"\"\n",
        "entry_point": "has_close",
        "test": (
            "def check(candidate):\n"
            "    assert candidate([1.0, 2.0, 3.0], 0.5) == False\n"
            "    assert candidate([1.0, 2.0, 2.2], 0.5) == True\n"
        ),
        "canonical_solution": "    return False\n",
    }
    formatted = format_humaneval_problem(sample)
    assert formatted["id"] == "humaneval_0"
    assert "check(has_close)" in formatted["test_code"]

    grader = PythonJailGrader(use_sandbox=False, workspace=str(tmp_path))

    good_code = (
        "def has_close(nums, thresh):\n"
        "    for i in range(len(nums)):\n"
        "        for j in range(i + 1, len(nums)):\n"
        "            if abs(nums[i] - nums[j]) < thresh:\n"
        "                return True\n"
        "    return False\n"
    )
    res_pass = grader.grade(good_code, formatted["test_code"])
    assert res_pass.passed is True

    bad_code = "def has_close(nums, thresh):\n    return False\n"
    res_fail = grader.grade(bad_code, formatted["test_code"])
    assert res_fail.passed is False
    assert "AssertionError" in res_fail.formatted_feedback or "Assertion" in res_fail.error_type


def test_jsonl_dataset_loader_and_load_benchmark(tmp_path):
    jsonl_file = tmp_path / "custom.jsonl"
    rows = [
        {"id": "p1", "description": "Return x + 1.", "test_code": "assert inc(1) == 2", "difficulty": "easy"},
        {"id": "p2", "description": "Return x * 2.", "test_code": "assert dbl(3) == 6", "difficulty": "medium"},
        {"id": "p3", "description": "Return x - 1.", "test_code": "assert dec(2) == 1", "difficulty": "easy"},
        {"id": "p4", "description": "Return x ** 2.", "test_code": "assert sq(4) == 16", "difficulty": "hard"},
    ]
    jsonl_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    train_p, eval_p = load_benchmark("jsonl", dataset_path=str(jsonl_file), train_ratio=0.5)
    assert len(train_p) == 2
    assert len(eval_p) == 2
    assert all({"id", "description", "test_code", "difficulty"}.issubset(p.keys()) for p in train_p + eval_p)


def test_batched_turn1_rollouts_and_selective_retry(tmp_path):
    good_resp = (
        "<think>\nCheck edge cases.\n```python\nassert add(1, 2) == 3\n```\n</think>\n"
        "```python\ndef add(a, b):\n    return a + b\n```"
    )
    bad_resp = (
        "<think>\nTry subtracting.\n</think>\n"
        "```python\ndef add(a, b):\n    return a - b\n```"
    )

    class BatchFakeLLM:
        def __init__(self):
            self.batch_calls = 0
            self.batch_sizes = []
            self.single_calls = 0

        def generate_batch(self, messages_list, force_prefix=None):
            self.batch_calls += 1
            self.batch_sizes.append(len(messages_list))
            # 2 pass on Turn 1, 2 fail on Turn 1
            return [good_resp, bad_resp, good_resp, bad_resp]

        def generate(self, messages, force_prefix=None):
            self.single_calls += 1
            # Fix on Turn 2
            return good_resp

    llm = BatchFakeLLM()
    grader = PythonJailGrader(use_sandbox=False, workspace=str(tmp_path))
    mdp = MultiTurnMDP(grader=grader, llm=llm, max_turns=3)

    problem = {
        "id": "batch_add",
        "description": "Write add(a, b) returning a + b.",
        "test_code": "assert add(1, 2) == 3\nassert add(-1, 5) == 4",
    }

    trajs = mdp.run_episodes_batch(problem, group_size=4)
    assert len(trajs) == 4
    assert llm.batch_calls == 1
    assert llm.batch_sizes == [4]
    assert llm.single_calls == 2  # Only the 2 Turn-1 failures retried on Turn 2
    assert [t.num_turns for t in trajs] == [1, 2, 1, 2]
    assert all(t.solved for t in trajs)


def test_telemetry_logger_jsonl(tmp_path):
    logger = TelemetryLogger(output_dir=str(tmp_path), use_wandb=False, use_tensorboard=False)
    logger.log({"reward/mean": 1.25, "rollout/solve_rate": 0.5}, step=1)
    logger.log({"grpo/loss": -0.012, "grpo/kl": 0.004}, step=2)
    logger.close()

    lines = (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    rec1 = json.loads(lines[0])
    rec2 = json.loads(lines[1])
    assert rec1["step"] == 1 and rec1["reward/mean"] == 1.25
    assert rec2["step"] == 2 and rec2["grpo/kl"] == 0.004
