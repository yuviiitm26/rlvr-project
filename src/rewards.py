"""
Reward Functions for RLVR Training.

Implements deterministic, verifiable reward signals that serve as the
optimization target for the RL loop.

Key design constraint: ALL rewards must be deterministic and verifiable.
No learned reward models (that's RLHF). The compiler is the judge.

Reward Types:
  1. Binary:       R ∈ {0, 1} — simplest signal, pass or fail.
  2. Discounted:   γ^(t-1) — incentivizes fewer turns to solution.
  3. Format:       Bonus for structured output (code blocks, think tags).

Group Normalization (GRPO):
  A_i = (r_i - mean(R)) / (std(R) + ε)

  This is the core of GRPO: for each prompt, generate G completions,
  compute rewards, normalize within the group. The advantage tells the
  policy gradient which completions to reinforce (positive) vs. suppress
  (negative) *relative to the group*.

Algorithmic Improvements:
  - DAPO: Skip zero-variance groups (no gradient signal).
  - Dr. GRPO: No trajectory length normalization (prevents verbosity hacking).
"""

from dataclasses import dataclass
import re
from typing import List

import numpy as np


# ════════════════════════════════════════════════════════════════════
# Configuration
# ════════════════════════════════════════════════════════════════════

@dataclass
class RewardConfig:
    """Configuration for 8-tier verifiable reward computation."""

    discount_gamma: float = 0.9
    """Per-turn discount factor. γ=0.9 means solving on turn 2 gives 0.9x reward."""

    binary_only: bool = False
    """If True, ignore dense shaping — pure binary {0, 1} rewards."""

    format_reward_weight: float = 0.2
    """Max format compliance bonus (+0.1 <think> + 0.1 code block after </think>)."""

    syntax_reward_weight: float = 0.3
    """Bonus for code that compiles and executes past syntax/name/type checks."""

    logic_reward_weight: float = 1.0
    """Max logic pass-ratio reward (scaled by bounded coverage & turn discount)."""

    coverage_floor: float = 0.85
    """Lower bound for coverage multiplier: floor + (1 - floor) * cov_ratio."""

    speed_reward_fast: float = 0.5
    """Optimization bonus for passing solutions completing in < 0.1s."""

    speed_reward_medium: float = 0.2
    """Optimization bonus for passing solutions completing in < 0.5s."""

    length_penalty_per_1k: float = 0.05
    """Penalty per 1,000 generated characters."""

    length_penalty_cap: float = 0.5
    """Maximum magnitude of length penalty."""

    prm_weight: float = 1.0
    """Multiplier applied to HeuristicPRM score (raw max = 0.5)."""

    self_verify_weight: float = 1.0
    """Multiplier applied to self-verification bonus (raw max = 0.5)."""

    ast_complexity_weight: float = 1.0
    """Multiplier applied to AST cyclomatic complexity bonus/penalty (-0.3 to +0.2)."""

    max_turns: int = 4
    """Maximum turns allowed in an episode."""

    @classmethod
    def from_dict(cls, overrides: dict | None) -> "RewardConfig":
        """Build a RewardConfig from a YAML/dict mapping, ignoring unknown keys."""
        if not overrides:
            return cls()
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in overrides.items() if k in valid_fields}
        return cls(**filtered)


# ════════════════════════════════════════════════════════════════════
# Scalar Reward Functions
# ════════════════════════════════════════════════════════════════════

def binary_reward(passed: bool) -> float:
    """
    Simple binary reward: 1.0 for pass, 0.0 for fail.

    This is the baseline reward signal. It's maximally sparse —
    the model gets zero information about *how close* it was.
    But it's perfectly verifiable and deterministic.
    """
    return 1.0 if passed else 0.0


def discounted_reward(passed: bool, turn: int, gamma: float = 0.9) -> float:
    """
    Turn-discounted reward: γ^(t-1) for success on turn t.

    Incentivizes the model to solve problems in fewer attempts:
      Turn 1 correct → reward = 1.000  (γ^0)
      Turn 2 correct → reward = 0.900  (γ^1)
      Turn 3 correct → reward = 0.810  (γ^2)
      Turn 4 correct → reward = 0.729  (γ^3)
      Never correct  → reward = 0.000

    This creates a smooth gradient that rewards both correctness AND
    efficiency. The model learns that first-attempt solutions are more
    valuable than iterative debugging.

    Args:
        passed: Whether the code passed all tests.
        turn:   1-indexed turn number when the solution succeeded.
        gamma:  Discount factor ∈ (0, 1).

    Returns:
        Discounted reward ∈ [0, 1].
    """
    if not passed:
        return 0.0
    if turn < 1:
        raise ValueError(f"Turn must be >= 1, got {turn}")
    return gamma ** (turn - 1)


def dense_pass_ratio_reward(passed_tests: int, total_tests: int) -> float:
    """
    Dense reward signal based on fraction of passing tests.

    Instead of binary {0, 1}, returns k/N where k = number of passing
    assertions and N = total assertions. This helps the 0.5B model learn
    from partial successes during early training.

    Examples:
      5/5 tests pass → reward = 1.0  (full credit)
      3/5 tests pass → reward = 0.6  (partial credit)
      0/5 tests pass → reward = 0.0  (no credit)

    When to use: Early curriculum stages where the model frequently gets
    some assertions right but not all. The dense signal provides a
    smoother gradient than binary pass/fail.

    Args:
        passed_tests: Number of assertions that passed.
        total_tests:  Total number of assertions.

    Returns:
        Reward ∈ [0.0, 1.0].
    """
    if total_tests <= 0:
        return 0.0
    return min(passed_tests / total_tests, 1.0)



# ────────────────────────────────────────────────────────────────
# Process Reward Model (PRM) Scaffolding
# ────────────────────────────────────────────────────────────────

class HeuristicPRM:
    """
    Scaffolding for a Process Reward Model (PRM) ala OpenAI's o1.
    
    Currently implemented as a Heuristic PRM to evaluate the quality 
    of the intermediate reasoning steps inside <think> tags. 
    This class is designed to be hot-swappable with a Neural PRM (e.g., 
    a HuggingFace sequence classification model) when scaling up compute.
    """
    def __init__(self):
        # Keyword triggers for heuristic evaluation
        self.planning_words = [r"\bfirst\b", r"\bthen\b", r"\bfinally\b", r"\bstep \d+\b", r"^\s*\d+\.\s+"]
        self.edge_case_words = [r"edge case", r"empty", r"negative", r"zero", r"boundary", r"null", r"none"]
        self.reflection_words = [r"wait", r"actually", r"however", r"incorrect", r"let me", r"re-read", r"rethink", r"no,"]
        self.complexity_words = [r"time complexity", r"o\(n", r"space complexity", r"efficient", r"optimize"]

    def evaluate(self, think_content: str) -> float:
        """
        Evaluates the reasoning trace and assigns a dense process reward.
        Max process reward = 0.5
        """
        if not think_content or not think_content.strip():
            return 0.0

        think_lower = think_content.lower()
        prm_score = 0.0

        # 1. Structure (0.1): Did it break thoughts into multiple paragraphs?
        paragraphs = [p for p in think_content.split("\n\n") if p.strip()]
        if len(paragraphs) >= 3:
            prm_score += 0.1

        # 2. Planning (0.1): Did it formulate a step-by-step plan?
        if any(re.search(pattern, think_lower, re.MULTILINE) for pattern in self.planning_words):
            prm_score += 0.1

        # 3. Edge Cases (0.1): Did it consider boundary conditions?
        if any(re.search(pattern, think_lower) for pattern in self.edge_case_words):
            prm_score += 0.1

        # 4. Reflection (0.1): Did it exhibit self-correction or critique?
        if any(re.search(pattern, think_lower) for pattern in self.reflection_words):
            prm_score += 0.1

        # 5. Complexity (0.1): Did it analyze algorithm efficiency?
        if any(re.search(pattern, think_lower) for pattern in self.complexity_words):
            prm_score += 0.1

        return prm_score


def format_compliance_reward(response: str) -> float:
    """
    Reward for proper response formatting.

    Why this matters: During RL training, the model can drift toward
    unstructured outputs. Format rewards provide gentle regularization
    that keeps outputs parseable by the code extraction pipeline.

    Checks:
      - Code wrapped in ```python ... ``` blocks  → +0.5
      - Reasoning wrapped in <think>...</think>    → +0.5

    Returns:
        Score ∈ [0.0, 1.0].
    """
    score = 0.0
    has_think = "<think>" in response and "</think>" in response
    code_region = response[response.lower().rfind("</think>") + len("</think>"):] if has_think else response

    # Check for properly delimited code blocks AFTER </think>
    if "```python" in code_region:
        after_open = code_region[code_region.index("```python") + 9 :]
        if "```" in after_open:
            score += 0.5

    # Check for reasoning tags appearing before the final code block
    if has_think:
        score += 0.5

    return score


def composite_reward(
    exec_result: "ExecutionResult",
    turn: int,
    response: str,
    config: RewardConfig,
    current_discount: float = None,
) -> float:
    """
    Implements an 8-tier Dense Reward Scorecard (DeepSeek-R1 + OpenAI o1 Hybrid).

    Reward Tiers:
      1. Formatting Reward       (+0.2 max)  — <think> tags + ```python blocks
      2. Syntax Reward            (+0.3 max)  — Code compiles without SyntaxError
      3. Logic Reward             (+1.0 max)  — Partial credit per test passed
         └─ Coverage Scaling      (×ratio)    — Penalizes dead/unreachable code
         └─ Adaptive Discount     (×gamma)    — Error-severity-based turn penalty
      4. Optimization Reward      (+0.5 max)  — Fast execution (<0.1s bonus)
      5. Length Penalty            (-0.5 max)  — Discourages verbose rambling
      6. Process Reward (PRM)     (+0.5 max)  — Heuristic reasoning quality
      7. Self-Verification        (+0.5 max)  — Model writes & passes own tests
      8. AST Complexity           (-0.3/+0.2) — Cyclomatic complexity scoring

    Theoretical Max Score ≈ 3.2  (all bonuses, zero penalties, turn 1 solve)
    """
    if config.binary_only:
        return binary_reward(bool(getattr(exec_result, "passed", False)))

    total_reward = 0.0

    # 1. Formatting Reward (default +0.2 max: half for <think>, half for code block after </think>)
    fmt_half = config.format_reward_weight * 0.5
    has_think = "<think>" in response and "</think>" in response
    if has_think:
        total_reward += fmt_half
    code_region = response[response.lower().rfind("</think>") + len("</think>"):] if has_think else response
    if "```python" in code_region and code_region.count("```") >= 2:
        total_reward += fmt_half

    # 2. Syntax Reward (default +0.3 max)
    error_type = getattr(exec_result, "error_type", "None")
    syntax_failures = ["Syntax_Error", "Indentation_Error", "Name_Error", "Type_Error"]

    if error_type not in syntax_failures and not (error_type == "None" and not exec_result.passed and exec_result.return_code != 0):
        total_reward += config.syntax_reward_weight

    # 3. Logic Reward (default +1.0 max)
    passed_tests = getattr(exec_result, "tests_passed", 0)
    total_tests = getattr(exec_result, "total_tests", 0)

    if total_tests > 0:
        logic_score = (passed_tests / total_tests) * config.logic_reward_weight

        # --- Coverage Reward Scaling (bounded) ---
        cov_hit = getattr(exec_result, "coverage_hit", 0)
        cov_total = getattr(exec_result, "coverage_total", 0)

        if cov_total > 0 and passed_tests == total_tests:
            cov_ratio = min(cov_hit / cov_total, 1.0)
            floor = config.coverage_floor
            logic_score = logic_score * (floor + (1.0 - floor) * cov_ratio)

        # Discount logic score by turn to penalize multi-turn thrashing
        if current_discount is None:
            discounted_logic = logic_score * (config.discount_gamma ** (turn - 1))
        else:
            discounted_logic = logic_score * current_discount
        total_reward += discounted_logic

    # 4. Optimization Reward (default +0.5 / +0.2)
    if exec_result.passed and passed_tests == total_tests and total_tests > 0:
        elapsed = getattr(exec_result, "elapsed_seconds", 999.0)
        if elapsed < 0.1:
            total_reward += config.speed_reward_fast
        elif elapsed < 0.5:
            total_reward += config.speed_reward_medium

    # 5. Length & Efficiency Penalty (default -0.05/1k chars, capped at -0.5)
    length_penalty = -(len(response) / 1000.0) * config.length_penalty_per_1k
    length_penalty = max(length_penalty, -config.length_penalty_cap)
    total_reward += length_penalty

    # 6. Process Reward Model (PRM) (default +0.5 max)
    if config.prm_weight > 0:
        think_match = re.search(r'<think>(.*?)</think>', response, re.DOTALL | re.IGNORECASE)
        if think_match:
            think_content = think_match.group(1)
            prm = HeuristicPRM()
            total_reward += prm.evaluate(think_content) * config.prm_weight

    # 7. Self-Verification Reward (default +0.5 max)
    sv_passed = getattr(exec_result, "sv_passed", 0)
    sv_total = getattr(exec_result, "sv_total", 0)

    if config.self_verify_weight > 0 and exec_result.passed and passed_tests == total_tests and total_tests > 0:
        if sv_total > 0:
            if sv_passed == sv_total and sv_total >= 2:
                total_reward += 0.5 * config.self_verify_weight
            else:
                total_reward += (sv_passed / sv_total) * 0.2 * config.self_verify_weight

    # 8. AST Complexity Bonus/Penalty (default -0.3 to +0.2)
    if config.ast_complexity_weight > 0 and exec_result.passed and passed_tests == total_tests and total_tests > 0:
        import ast
        try:
            tree = ast.parse(exec_result.raw_code)
            complexity = 1
            for node in ast.walk(tree):
                if isinstance(node, (ast.If, ast.For, ast.While, ast.Try, ast.ExceptHandler, ast.With, ast.ListComp, ast.DictComp)):
                    complexity += 1

            ast_delta = 0.0
            if complexity <= 3:
                ast_delta = 0.2
            elif complexity <= 5:
                ast_delta = 0.1
            elif complexity > 10:
                ast_delta = -0.3
            elif complexity > 7:
                ast_delta = -0.1
            total_reward += ast_delta * config.ast_complexity_weight
        except Exception:
            pass

    return total_reward


# ════════════════════════════════════════════════════════════════════
# GRPO Group-Level Computation
# ════════════════════════════════════════════════════════════════════

def compute_grpo_advantages(
    rewards: List[float],
    codes: List[str] = None,
    epsilon: float = 1e-6,
    std_floor: float = 0.1,
) -> List[float]:
    """
    Compute GRPO group-relative advantages with small-std damping:

        A_i = (r_i - mean(R)) / max(std(R), std_floor)

    Using std_floor (Dr. GRPO-style variance damping) prevents tiny dense-reward
    differences (e.g. length penalty noise on 4/4-pass batches) from exploding
    into large ±1.5 advantages while keeping normal pass/fail batches unchanged.

    If `codes` is provided, applies μ-GRPO (Inverse Frequency Scaling):
    Advantages are divided by the frequency of identical generated code strings
    to penalize mode collapse and frequency bias.
    """
    n = len(rewards)
    if n == 0:
        return []

    mean_r = sum(rewards) / n
    variance = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = variance ** 0.5

    # Zero-variance guard
    if std_r < epsilon:
        return [0.0] * n

    denom = max(std_r, std_floor)
    advantages = [(r - mean_r) / denom for r in rewards]

    # μ-GRPO Inverse Frequency Scaling
    if codes is not None and len(codes) == len(advantages):
        freqs = {}
        for c in codes:
            freqs[c] = freqs.get(c, 0) + 1

        for i, c in enumerate(codes):
            advantages[i] = advantages[i] / freqs[c]

    return advantages


def should_skip_batch_dapo(
    rewards: List[float],
    solved_flags: List[bool] = None,
    epsilon: float = 1e-6,
    min_std: float = 0.08,
    same_outcome_min_spread: float = 0.25,
) -> bool:
    """
    DAPO dynamic sampling: skip uninformative / noise-only reward batches.

    With dense 8-tier rewards (length penalty, HeuristicPRM), a 4/4-pass or
    4/4-fail batch rarely has *literally* zero variance (e.g. [1.82, 1.84, 1.81, 1.83]).
    Skipping batches with std < min_std, or same pass/fail outcome with
    reward spread < same_outcome_min_spread, prevents GRPO from amplifying
    length/keyword noise into destructive policy updates.
    """
    if len(rewards) < 2:
        return True

    std_r = float(np.std(rewards))
    if std_r < max(epsilon, min_std):
        return True

    if solved_flags is not None and len(solved_flags) == len(rewards):
        all_same_outcome = all(solved_flags) or not any(solved_flags)
        if all_same_outcome and (max(rewards) - min(rewards)) < same_outcome_min_spread:
            return True

    return False
