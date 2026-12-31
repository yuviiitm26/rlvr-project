"""Unit tests for MultiTurnMDP code extraction, self-correction, and -100 trajectory masking."""

import ast
from pathlib import Path

from mdp import MultiTurnMDP, Turn
from sandbox_grader import PythonJailGrader


class _TwoTurnSelfCorrectLLM:
    def __init__(self):
        self.calls = 0
        self.turn2_feedback = ""

    def generate(self, messages, force_prefix=None):
        self.calls += 1
        if self.calls == 1:
            # Self-test block inside <think> + buggy unclosed solution fence after </think>
            return (
                "<think>\nSelf-test:\n```python\nassert add(1, 1) == 2\n```\n</think>\n"
                "```python\ndef add(a, b):\n    return a - b"
            )
        self.turn2_feedback = messages[-1]["content"]
        return (
            "<think>\nAssertionError caught; fix minus to plus.\n</think>\n"
            "```python\ndef add(a, b):\n    return a + b\n```"
        )


class _LoopingLLM:
    def generate(self, messages, force_prefix=None):
        return "<think>same</think>\n```python\ndef add(a, b):\n    return 0\n```"


def test_mdp_extract_code_and_multiturn_self_correction(tmp_path):
    grader = PythonJailGrader(workspace=str(tmp_path), use_sandbox=False)
    llm = _TwoTurnSelfCorrectLLM()
    mdp = MultiTurnMDP(grader=grader, llm=llm, max_turns=3)

    traj = mdp.run_episode(
        {
            "id": "test_add",
            "description": "Add two numbers.\n\nRequired function signature:\ndef add(a, b):",
            "test_code": "assert add(2, 3) == 5",
        }
    )

    assert traj.turns[0].extracted_code.startswith("def add")
    assert "AssertionError" in llm.turn2_feedback
    assert traj.solved
    assert traj.num_turns == 2


def test_mdp_repetitive_loop_penalty(tmp_path):
    grader = PythonJailGrader(workspace=str(tmp_path), use_sandbox=False)
    mdp = MultiTurnMDP(grader=grader, llm=_LoopingLLM(), max_turns=3)

    traj = mdp.run_episode(
        {
            "id": "test_loop",
            "description": "Add two numbers.",
            "test_code": "assert add(2, 3) == 5",
        }
    )

    assert not traj.solved
    assert traj.num_turns == 2
    assert traj.final_reward == -1.0
    assert traj.turns[-1].execution_result.error_type == "Repetitive_Loop"


def test_build_masked_trajectory_no_duplication_and_exact_masking():
    # Load build_masked_trajectory via AST so test runs without GPU/Unsloth installed
    train_src = Path(__file__).resolve().parent.parent / "src" / "train_rlvr.py"
    tree = ast.parse(train_src.read_text(encoding="utf-8"))
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_masked_trajectory")

    class _FakeTorch:
        long = int

        @staticmethod
        def tensor(x, dtype=None):
            return x

        @staticmethod
        def empty(shape, dtype=None):
            return [[]]

    ns = {"torch": _FakeTorch()}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(train_src), "exec"), ns)
    build_masked_trajectory = ns["build_masked_trajectory"]

    class _MockChatMLTokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            out = ""
            for m in messages:
                out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
            if add_generation_prompt:
                out += "<|im_start|>assistant\n"
            return out

        def __call__(self, text, add_special_tokens=False):
            class _Out:
                input_ids = [ord(c) for c in text]

            return _Out()

    tok = _MockChatMLTokenizer()
    t1_msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "U1"}]
    t2_msgs = t1_msgs + [{"role": "assistant", "content": "A1"}, {"role": "user", "content": "U2"}]
    t3_msgs = t2_msgs + [{"role": "assistant", "content": "A2"}, {"role": "user", "content": "U3"}]
    turns = [
        Turn(1, t1_msgs, "A1", "", None, 0.0, 0.0),
        Turn(2, t2_msgs, "A2", "", None, 0.0, 0.0),
        Turn(3, t3_msgs, "A3", "", None, 1.0, 0.0),
    ]

    inp, lbl = build_masked_trajectory(tok, turns, max_length=4096)
    decoded_full = "".join(chr(c) for c in inp[0])
    decoded_unmasked = "".join(chr(c) for c in lbl[0] if c != -100)

    expected_full = tok.apply_chat_template(t3_msgs + [{"role": "assistant", "content": "A3"}], tokenize=False)
    assert decoded_full == expected_full
    assert decoded_full.count("SYS") == 1
    assert decoded_full.count("U1") == 1
    assert decoded_full.count("U2") == 1
    assert decoded_unmasked == "A1<|im_end|>\nA2<|im_end|>\nA3<|im_end|>\n"
