"""
Data Loader for RLVR Training.

Loads the MBPP sanitized dataset from HuggingFace and provides:
  1. Automatic difficulty classification based on reference solution complexity
  2. Curriculum-aware problem ordering for phased training
  3. Clean 80/20 train/eval split
"""

import ast
import json
from pathlib import Path
import random
from datasets import load_dataset, concatenate_datasets
from typing import List, Dict, Tuple, Optional


def _extract_target_signatures(code: str, test_list: List[str]) -> List[str]:
    """
    Extract function/class signature(s) from the reference code WITHOUT
    leaking the implementation body.

    Matches definitions against names referenced in test_list so helper
    functions are excluded whenever possible.
    """
    # Collect identifier names referenced in assertions
    referenced_names = set()
    for test in test_list:
        try:
            test_tree = ast.parse(test)
            for node in ast.walk(test_tree):
                if isinstance(node, ast.Name):
                    referenced_names.add(node.id)
        except SyntaxError:
            continue

    signatures: List[str] = []
    fallback_sigs: List[str] = []
    try:
        tree = ast.parse(code)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                args_str = ast.unparse(node.args)
                ret_str = f" -> {ast.unparse(node.returns)}" if node.returns else ""
                sig = f"{prefix} {node.name}({args_str}){ret_str}:"
                fallback_sigs.append(sig)
                if node.name in referenced_names:
                    signatures.append(sig)
            elif isinstance(node, ast.ClassDef):
                sig = f"class {node.name}:"
                fallback_sigs.append(sig)
                if node.name in referenced_names:
                    signatures.append(sig)
    except SyntaxError:
        return []

    return signatures if signatures else fallback_sigs[:1]


# ════════════════════════════════════════════════════════════════════
# Difficulty Classifier
# ════════════════════════════════════════════════════════════════════

def _classify_difficulty(code: str, test_list: List[str], prompt: str) -> str:
    """
    Heuristic difficulty classification based on the reference solution.
    
    Uses three signals:
      1. Lines of code in the reference solution (strongest signal)
      2. Number of test assertions (more tests = more edge cases = harder)
      3. Prompt complexity keywords (class, recursion, tree, graph, etc.)
    
    Thresholds are calibrated against the MBPP sanitized distribution:
      - Median code length ≈ 5 lines
      - 25th percentile ≈ 3 lines
      - 75th percentile ≈ 8 lines
    """
    code_lines = len(code.strip().split("\n"))
    num_tests = len(test_list)
    prompt_lower = prompt.lower()
    
    # Hard indicators: complex data structures, algorithms, or classes
    hard_keywords = ["class ", "recursion", "tree", "graph", "matrix", 
                     "dynamic programming", "heap", "trie", "linked list",
                     "binary search", "backtrack"]
    has_hard_keyword = any(kw in prompt_lower for kw in hard_keywords)
    
    # Score-based classification (higher = harder)
    difficulty_score = 0
    
    # Signal 1: Code length (strongest weight)
    if code_lines <= 4:
        difficulty_score += 0
    elif code_lines <= 8:
        difficulty_score += 1
    elif code_lines <= 15:
        difficulty_score += 2
    else:
        difficulty_score += 3
    
    # Signal 2: Test count
    if num_tests >= 4:
        difficulty_score += 1
    
    # Signal 3: Keywords
    if has_hard_keyword:
        difficulty_score += 2
    
    # Classify
    if difficulty_score <= 1:
        return "easy"
    elif difficulty_score <= 3:
        return "medium"
    else:
        return "hard"


# ════════════════════════════════════════════════════════════════════
# Curriculum Scheduler
# ════════════════════════════════════════════════════════════════════

class CurriculumScheduler:
    """
    3-Phase Curriculum Learning Scheduler.
    
    Controls which problems the model sees at each training step,
    progressively increasing difficulty as the model's LoRA adapters
    stabilize and start producing meaningful code.
    
    Phase 1 (Steps 1 → phase1_end):
        EASY problems only. The model learns basic Python syntax,
        function signatures, and the <think>→```python``` format.
        Reward signal is strong and consistent → stable initial gradients.
        
    Phase 2 (Steps phase1_end → phase2_end):  
        EASY + MEDIUM problems shuffled together. The model starts
        encountering algorithmic challenges (hash maps, DP, recursion)
        while still getting "warm-up" easy problems for gradient stability.
        
    Phase 3 (Steps phase2_end → end):
        ALL problems (Easy + Medium + Hard) shuffled. The model faces
        full-difficulty challenges like LRU Cache, backtracking, etc.
        By now the LoRA weights are well-initialized and can handle
        the sparse reward signal from hard problems.
    
    Architecture:
      ┌──────────┐    ┌──────────────────┐    ┌──────────────────┐
      │ Phase 1   │───►│ Phase 2           │───►│ Phase 3           │
      │ EASY only │    │ EASY + MEDIUM     │    │ EASY+MEDIUM+HARD │
      │ Steps 1-N │    │ Steps N-M         │    │ Steps M-End       │
      └──────────┘    └──────────────────┘    └──────────────────┘
         High reward      Moderate reward         Sparse reward
         ▼ Stable ∇       ▼ Growing ∇             ▼ Full reasoning
    """
    
    def __init__(
        self,
        problems: List[Dict],
        phase1_end: int = 40,
        phase2_end: int = 120,
        seed: int = 42,
    ):
        """
        Args:
            problems:   All training problems (with 'difficulty' key).
            phase1_end: Last step of Phase 1 (easy only).
            phase2_end: Last step of Phase 2 (easy + medium).
            seed:       Random seed for reproducible shuffling.
        """
        self.phase1_end = phase1_end
        self.phase2_end = phase2_end
        self.seed = seed
        self.rng = random.Random(seed)
        
        # Partition problems by difficulty
        self.easy = [p for p in problems if p.get("difficulty") == "easy"]
        self.medium = [p for p in problems if p.get("difficulty") == "medium"]
        self.hard = [p for p in problems if p.get("difficulty") == "hard"]
        
        print(f"[Curriculum] Problem distribution: "
              f"Easy={len(self.easy)}, Medium={len(self.medium)}, Hard={len(self.hard)}")
        print(f"[Curriculum] Phase 1 (Easy only): Steps 1-{phase1_end}")
        print(f"[Curriculum] Phase 2 (Easy+Medium): Steps {phase1_end+1}-{phase2_end}")
        print(f"[Curriculum] Phase 3 (All): Steps {phase2_end+1}+")
    
    def get_current_phase(self, step: int) -> int:
        """Returns the current phase number (1, 2, or 3)."""
        if step <= self.phase1_end:
            return 1
        elif step <= self.phase2_end:
            return 2
        else:
            return 3
    
    def get_problem_pool(self, step: int) -> List[Dict]:
        """
        Returns the pool of problems available at the current step.
        
        The pool grows as training progresses:
          Phase 1 → Easy only
          Phase 2 → Easy + Medium
          Phase 3 → Easy + Medium + Hard
        """
        phase = self.get_current_phase(step)
        
        if phase == 1:
            pool = list(self.easy)
        elif phase == 2:
            pool = list(self.easy) + list(self.medium)
        else:
            pool = list(self.easy) + list(self.medium) + list(self.hard)
        
        self.rng.shuffle(pool)
        return pool
    
    def get_epoch_problems(self, epoch: int, step_offset: int, total_steps_per_epoch: int) -> List[Dict]:
        """
        Returns a full epoch's worth of problems, ordered by curriculum phase,
        sampling WITHOUT replacement inside each phase pool so problems aren't
        randomly repeated while others are skipped.
        """
        epoch_problems = []
        epoch_rng = random.Random(self.seed + epoch)
        phase_queues: Dict[int, List[Dict]] = {}
        seen_ids = set()

        def _next_from_phase(phase: int) -> Dict:
            if phase not in phase_queues or not phase_queues[phase]:
                if phase == 1:
                    candidates = list(self.easy)
                elif phase == 2:
                    candidates = list(self.easy) + list(self.medium)
                else:
                    candidates = list(self.easy) + list(self.medium) + list(self.hard)
                if not candidates:
                    candidates = list(self.easy) + list(self.medium) + list(self.hard)
                # Prefer problems not yet used in this epoch
                unseen = [p for p in candidates if p["id"] not in seen_ids]
                pool = unseen if unseen else candidates
                epoch_rng.shuffle(pool)
                phase_queues[phase] = pool
            return phase_queues[phase].pop()

        for local_step in range(total_steps_per_epoch):
            global_step = step_offset + local_step + 1
            phase = self.get_current_phase(global_step)
            problem = _next_from_phase(phase)
            seen_ids.add(problem["id"])
            epoch_problems.append(problem)

        return epoch_problems


# ════════════════════════════════════════════════════════════════════
# Main Data Loading Function
# ════════════════════════════════════════════════════════════════════

def get_mbpp_80_20() -> Tuple[List[Dict], List[Dict]]:
    """
    Loads the sanitized MBPP dataset from HuggingFace.
    Combines train, test, and validation splits (420 total problems),
    allocating 374 for training and 46 for evaluation.
    
    Each problem is tagged with an auto-classified difficulty level
    based on the reference solution complexity.
    """
    print("[Data Loader] Loading MBPP 'sanitized' dataset from HuggingFace...")
    dataset_name = "google-research-datasets/mbpp"
    try:
        ds_train = load_dataset(dataset_name, "sanitized", split="train")
        ds_test = load_dataset(dataset_name, "sanitized", split="test")
        ds_val = load_dataset(dataset_name, "sanitized", split="validation")
    except Exception:
        dataset_name = "mbpp"
        ds_train = load_dataset(dataset_name, "sanitized", split="train")
        ds_test = load_dataset(dataset_name, "sanitized", split="test")
        ds_val = load_dataset(dataset_name, "sanitized", split="validation")
        
    full_dataset = concatenate_datasets([ds_train, ds_test, ds_val])
    
    # 374 for training, remaining 46 for evaluation
    train_dataset = full_dataset.select(range(min(374, len(full_dataset))))
    eval_dataset = full_dataset.select(range(min(374, len(full_dataset)), len(full_dataset)))
    
    def format_problem(row) -> Dict:
        # Combine only real assertions into the test script (no trailing print
        # statement, which wrap_tests would otherwise count as a free passing test).
        test_code = "\n".join(row["test_list"])

        # Extract the expected function signature(s) so valid solutions don't
        # fail assertions due to guessing the wrong function name or arg order.
        signatures = _extract_target_signatures(row["code"], row["test_list"])
        description = row["prompt"]
        if signatures:
            sig_block = "\n".join(signatures)
            description = f"{description}\n\nRequired function signature:\n{sig_block}"

        # Auto-classify difficulty using the reference solution
        difficulty = _classify_difficulty(
            code=row["code"],
            test_list=row["test_list"],
            prompt=row["prompt"],
        )

        return {
            "id": f"mbpp_{row['task_id']}",
            "description": description,
            "raw_prompt": row["prompt"],
            "signatures": signatures,
            "test_code": test_code,
            "test_list": row["test_list"],
            "difficulty": difficulty,
        }
        
    train_formatted = [format_problem(row) for row in train_dataset]
    eval_formatted = [format_problem(row) for row in eval_dataset]
    
    # Log the difficulty distribution
    from collections import Counter
    train_dist = Counter(p["difficulty"] for p in train_formatted)
    print(f"[Data Loader] Loaded {len(train_formatted)} Train problems: {dict(train_dist)}")
    print(f"[Data Loader] Loaded {len(eval_formatted)} Eval problems.")
    
    return train_formatted, eval_formatted


# ════════════════════════════════════════════════════════════════════
# Pluggable Benchmarks: HumanEval & Custom JSONL
# ════════════════════════════════════════════════════════════════════

def format_humaneval_problem(row: Dict) -> Dict:
    """Format a single `openai/openai_humaneval` row into our standard problem dict."""
    task_id = row["task_id"]
    entry_point = row["entry_point"]
    prompt_stub = row["prompt"].rstrip()
    test_suite = row["test"].rstrip() + f"\ncheck({entry_point})"
    canonical = row.get("canonical_solution", "")

    description = (
        "Complete the following Python function so it satisfies its docstring and passes all tests.\n\n"
        f"```python\n{prompt_stub}\n```"
    )
    difficulty = _classify_difficulty(
        code=f"def {entry_point}():\n{canonical}",
        test_list=[ln for ln in row["test"].splitlines() if "assert " in ln],
        prompt=prompt_stub,
    )
    return {
        "id": task_id.replace("/", "_").lower(),
        "description": description,
        "raw_prompt": prompt_stub,
        "entry_point": entry_point,
        "test_code": test_suite,
        "test_list": [test_suite],
        "difficulty": difficulty,
        "benchmark": "humaneval",
    }


def get_humaneval(train_split_ratio: float = 0.0) -> Tuple[List[Dict], List[Dict]]:
    """
    Loads the HumanEval benchmark (`openai/openai_humaneval`, 164 problems).

    By default (`train_split_ratio=0.0`), returns `([], all_164_eval_problems)`
    for zero-shot held-out evaluation. Pass a non-zero ratio (e.g. 0.7) to split
    for RL training experiments.
    """
    print("[Data Loader] Loading HumanEval ('openai/openai_humaneval') from HuggingFace...")
    ds = load_dataset("openai/openai_humaneval", split="test")
    formatted = [format_humaneval_problem(row) for row in ds]

    if train_split_ratio <= 0.0:
        print(f"[Data Loader] Loaded {len(formatted)} HumanEval Eval problems (eval-only).")
        return [], formatted

    split_idx = max(1, min(len(formatted) - 1, int(len(formatted) * train_split_ratio)))
    train_p, eval_p = formatted[:split_idx], formatted[split_idx:]
    print(f"[Data Loader] Split HumanEval: {len(train_p)} Train / {len(eval_p)} Eval problems.")
    return train_p, eval_p


def format_apps_problem(row: Dict, max_io_tests: int = 10) -> Optional[Dict]:
    """
    Format a single `codeparrot/apps` competitive programming row into our
    standard problem dictionary (supports both stdin/stdout and call-based tests).
    Returns None if the row has no parseable test cases.
    """
    raw_io = row.get("input_output")
    if not raw_io:
        return None
    try:
        io_data = json.loads(raw_io) if isinstance(raw_io, str) else raw_io
    except (json.JSONDecodeError, TypeError):
        return None

    inputs = io_data.get("inputs") or []
    outputs = io_data.get("outputs") or []
    if not inputs or not outputs:
        return None

    diff_map = {
        "introductory": "easy",
        "interview": "medium",
        "competition": "hard",
    }
    difficulty = diff_map.get(str(row.get("difficulty", "interview")).lower(), "medium")
    question = str(row.get("question", "")).strip()
    pid = f"apps_{row.get('problem_id', 'unknown')}"
    fn_name = io_data.get("fn_name")

    if fn_name:
        test_lines = []
        for inp, out in zip(inputs[:max_io_tests], outputs[:max_io_tests]):
            if isinstance(inp, list):
                args_str = ", ".join(repr(a) for a in inp)
                test_lines.append(f"assert {fn_name}({args_str}) == {repr(out)}")
            else:
                test_lines.append(f"assert {fn_name}({repr(inp)}) == {repr(out)}")
        desc = f"{question}\n\nImplement the function `{fn_name}`."
        return {
            "id": pid,
            "description": desc,
            "test_code": "\n".join(test_lines),
            "test_list": test_lines,
            "difficulty": difficulty,
            "benchmark": "apps",
        }

    io_tests = [
        {"input": str(inp), "output": str(out)}
        for inp, out in zip(inputs[:max_io_tests], outputs[:max_io_tests])
    ]
    desc = (
        f"{question}\n\n"
        "Write a complete standalone Python program that reads from standard input "
        "(`sys.stdin` / `input()`) and prints the exact answer to standard output."
    )
    return {
        "id": pid,
        "description": desc,
        "test_code": "",
        "io_tests": io_tests,
        "test_list": [],
        "difficulty": difficulty,
        "benchmark": "apps",
    }


def get_apps(
    train_ratio: float = 0.8,
    max_problems: Optional[int] = None,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Load the APPS competitive programming benchmark (`codeparrot/apps`) from
    HuggingFace. Maps introductory -> easy, interview -> medium, competition -> hard.
    """
    print("[Data Loader] Loading APPS ('codeparrot/apps') from HuggingFace...")
    ds = load_dataset("codeparrot/apps", split="train", trust_remote_code=False)
    problems: List[Dict] = []
    for row in ds:
        formatted = format_apps_problem(row)
        if formatted is not None:
            problems.append(formatted)
            if max_problems is not None and len(problems) >= max_problems:
                break

    if len(problems) <= 1 or train_ratio <= 0.0:
        return [], problems
    split_idx = max(1, min(len(problems) - 1, int(len(problems) * train_ratio)))
    print(f"[Data Loader] Loaded APPS: {split_idx} Train / {len(problems) - split_idx} Eval problems.")
    return problems[:split_idx], problems[split_idx:]


def get_jsonl_dataset(jsonl_path: str, train_ratio: float = 0.8) -> Tuple[List[Dict], List[Dict]]:
    """
    Loads a custom JSONL coding benchmark.

    Each JSON line should contain:
      - `id` (optional, auto-numbered if missing)
      - `description` or `prompt` (problem statement)
      - `test_code` (string) OR `test_list` (list of assert strings) OR `io_tests` (list of {input, output})
      - `difficulty` (optional: 'easy' | 'medium' | 'hard', defaults to 'medium')
    """
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Custom JSONL dataset not found: {jsonl_path}")

    problems: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            desc = row.get("description") or row.get("prompt")
            if not desc:
                raise ValueError(f"Row {idx} in {jsonl_path} missing 'description' or 'prompt'.")
            test_list = row.get("test_list")
            io_tests = row.get("io_tests")
            test_code = row.get("test_code") or ("\n".join(test_list) if test_list else "")
            if not test_code and not io_tests:
                raise ValueError(f"Row {idx} in {jsonl_path} missing 'test_code', 'test_list', or 'io_tests'.")

            entry = {
                "id": str(row.get("id", f"custom_{idx}")),
                "description": desc,
                "test_code": test_code,
                "test_list": test_list or ([test_code] if test_code else []),
                "difficulty": str(row.get("difficulty", "medium")).lower(),
                "benchmark": "jsonl",
            }
            if io_tests:
                entry["io_tests"] = io_tests
            problems.append(entry)

    if len(problems) <= 1 or train_ratio <= 0.0:
        return [], problems
    if train_ratio >= 1.0:
        return problems, []

    split_idx = max(1, min(len(problems) - 1, int(len(problems) * train_ratio)))
    print(f"[Data Loader] Loaded custom JSONL ({jsonl_path}): {split_idx} Train / {len(problems) - split_idx} Eval.")
    return problems[:split_idx], problems[split_idx:]


def load_benchmark(
    benchmark: str = "mbpp",
    dataset_path: Optional[str] = None,
    train_ratio: float = 0.8,
) -> Tuple[List[Dict], List[Dict]]:
    """Unified benchmark dispatcher supporting 'mbpp', 'humaneval', 'apps', 'both', and 'jsonl'."""
    bench = benchmark.lower().strip()
    if bench == "mbpp":
        return get_mbpp_80_20()
    if bench == "humaneval":
        return get_humaneval(train_split_ratio=0.0 if train_ratio <= 0.0 else train_ratio)
    if bench == "apps":
        return get_apps(train_ratio=train_ratio)
    if bench == "both":
        mbpp_train, mbpp_eval = get_mbpp_80_20()
        _, he_eval = get_humaneval(train_split_ratio=0.0)
        return mbpp_train, mbpp_eval + he_eval
    if bench == "jsonl":
        if not dataset_path:
            raise ValueError("--dataset_path is required when --benchmark=jsonl.")
        return get_jsonl_dataset(dataset_path, train_ratio=train_ratio)
    raise ValueError(f"Unsupported benchmark '{benchmark}'. Choose from: mbpp, humaneval, apps, both, jsonl.")
