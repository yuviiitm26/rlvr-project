"""Unit tests for AST function signature extraction, difficulty classifier, and CurriculumScheduler."""

from data_loader import CurriculumScheduler, _classify_difficulty, _extract_target_signatures


def test_extract_target_signatures_excludes_helpers():
    code = """
def helper(x):
    return x * 2

def solve_problem(nums, target=0):
    return [helper(n) for n in nums if n > target]
"""
    tests = ["assert solve_problem([1, 2, 3], 1) == [4, 6]"]
    assert _extract_target_signatures(code, tests) == ["def solve_problem(nums, target=0):"]


def test_extract_target_signatures_handles_classes_and_async():
    class_code = """
class Counter:
    def __init__(self, start=0):
        self.val = start
"""
    assert _extract_target_signatures(class_code, ["c = Counter(5); assert c.val == 5"]) == ["class Counter:"]

    async_code = """
async def fetch_data(url: str, retries: int = 3) -> dict:
    return {'ok': True}
"""
    assert _extract_target_signatures(async_code, ["assert fetch_data is not None"]) == [
        "async def fetch_data(url: str, retries: int=3) -> dict:"
    ]


def test_difficulty_classifier_levels():
    assert _classify_difficulty("def f(x):\n    return x + 1", ["assert f(1) == 2"], "Add one.") == "easy"
    hard_code = "\n".join(["def dp(grid):"] + [f"    x{i} = {i}" for i in range(18)] + ["    return 0"])
    assert (
        _classify_difficulty(
            hard_code,
            ["assert dp([]) == 0"] * 4,
            "Solve using dynamic programming on a matrix.",
        )
        == "hard"
    )


def test_curriculum_scheduler_without_replacement_and_phase_bounds():
    problems = (
        [{"id": f"e{i}", "difficulty": "easy"} for i in range(60)]
        + [{"id": f"m{i}", "difficulty": "medium"} for i in range(30)]
        + [{"id": f"h{i}", "difficulty": "hard"} for i in range(10)]
    )
    sched = CurriculumScheduler(problems, phase1_end=40, phase2_end=80, seed=42)
    epoch = sched.get_epoch_problems(epoch=0, step_offset=0, total_steps_per_epoch=100)

    ids = [p["id"] for p in epoch]
    assert len(ids) == 100
    assert len(set(ids)) == 100  # zero duplicates in one epoch
    assert all(p["difficulty"] == "easy" for p in epoch[:40])
    assert all(p["difficulty"] in ("easy", "medium") for p in epoch[40:80])
