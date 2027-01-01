"""Unit tests for PythonJailGrader (dev mode) and the 8-tier verifiable reward engine."""

from sandbox_grader import PythonJailGrader
from rewards import (
    RewardConfig,
    composite_reward,
    compute_grpo_advantages,
    format_compliance_reward,
    should_skip_batch_dapo,
)


def test_partial_credit_and_assertion_traceback_with_quotes_and_dicts(tmp_path):
    grader = PythonJailGrader(workspace=str(tmp_path), use_sandbox=False)
    code = "def solve(x):\n    return {'k': 'v'} if x == 'a' else {'k': 'wrong'}\n"
    tests = "assert solve('a') == {'k': 'v'}\nassert solve(\"b\") == {'k': 'ok'}"

    res = grader.grade(code, tests)

    assert not res.passed
    assert res.tests_passed == 1
    assert res.total_tests == 2
    assert res.error_type == "Assertion_Failure"
    assert "AssertionError" in res.stderr
    assert "AssertionError" in res.formatted_feedback


def test_name_error_classified_without_fake_syntax_reward(tmp_path):
    grader = PythonJailGrader(workspace=str(tmp_path), use_sandbox=False)
    code = "def wrong_name(x):\n    return x\n"
    res = grader.grade(code, "assert solve(1) == 1")

    assert not res.passed
    assert res.error_type == "Name_Error"
    assert "NameError" in res.stderr

    response = f"<think>Trying a solution.</think>\n```python\n{code}```"
    reward = composite_reward(res, turn=1, response=response, config=RewardConfig())
    # Format (+0.2) minus tiny length penalty; must NOT get +0.3 syntax reward
    assert reward < 0.25


def test_coverage_excludes_docstrings_and_bounds_defensive_guards(tmp_path):
    grader = PythonJailGrader(workspace=str(tmp_path), use_sandbox=False)
    code = '''def double_list(xs):
    """Double every number in xs."""
    if not xs:
        return []
    return [x * 2 for x in xs]
'''
    res = grader.grade(code, "assert double_list([1, 2]) == [2, 4]")

    assert res.passed
    assert res.tests_passed == 1 and res.total_tests == 1
    # 4 executable statement lines (def, if, return [], return [...]) — docstring excluded
    assert res.coverage_total == 4

    response = f"<think>\nFirst handle empty edge case.\n</think>\n```python\n{code}```"
    reward = composite_reward(res, turn=1, response=response, config=RewardConfig())
    assert reward > 1.8


def test_format_compliance_requires_code_after_think():
    # Code block ONLY inside <think> should NOT earn the code-block bonus
    assert format_compliance_reward("<think>\n```python\nassert 1 == 1\n```\n</think>\nno code") == 0.5
    assert format_compliance_reward("<think>plan</think>\n```python\ndef f(): return 1\n```") == 1.0


def test_noise_aware_dapo_and_std_floor_damping():
    # 4/4-pass batch differing only by tiny length noise -> MUST skip
    assert should_skip_batch_dapo([1.82, 1.84, 1.81, 1.83], solved_flags=[True, True, True, True]) is True

    # 4/4-pass with real quality/speed spread -> KEEP
    assert should_skip_batch_dapo([2.20, 2.10, 1.50, 1.60], solved_flags=[True, True, True, True]) is False

    # Mixed pass/fail -> KEEP
    assert should_skip_batch_dapo([1.80, 0.30, 0.25, 1.75], solved_flags=[True, False, False, True]) is False

    # Small-std damping prevents +/-1.5 explosion on near-identical rewards
    damped = compute_grpo_advantages([1.82, 1.84, 1.81, 1.83])
    assert max(abs(a) for a in damped) < 0.2

    # Normal pass/fail batch retains standard GRPO scale
    normal = compute_grpo_advantages([1.80, 0.20, 0.20, 1.80])
    assert abs(normal[0] - 1.0) < 1e-6 and abs(normal[1] + 1.0) < 1e-6

    # mu-GRPO inverse frequency scaling downweights identical duplicate code
    dup = compute_grpo_advantages([1.80, 1.80, 0.20, 0.20], codes=["a", "a", "b", "c"])
    assert abs(dup[0] - 0.5) < 1e-6
    assert abs(dup[2] + 1.0) < 1e-6
