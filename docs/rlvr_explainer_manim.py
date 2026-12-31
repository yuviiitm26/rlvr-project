"""
Multi-Turn RLVR (GRPO) — 7-Scene Animated Explainer in Manim Community Edition.

Zero-LaTeX build (uses Pango Text + Unicode math), so it renders out-of-the-box
on Windows, Linux, or Colab without installing MiKTeX / TeXLive.

Quick Render Commands:
  pip install manim

  # Fast 480p preview (opens video when done)
  manim -pql docs/rlvr_explainer_manim.py RLVRExplainer

  # Crisp 1080p 60fps production render (16:9 landscape for LinkedIn / YouTube)
  manim -pqh docs/rlvr_explainer_manim.py RLVRExplainer

  # Vertical 1080x1920 render (Reels / Shorts)
  manim -qh -r 1080,1920 docs/rlvr_explainer_manim.py RLVRExplainer

  # Render a single scene (e.g. only Scene 5: GRPO math & -100 token masking)
  manim -pqh docs/rlvr_explainer_manim.py Scene5_GRPO
"""

import numpy as np
from manim import (
    BOLD,
    DOWN,
    LEFT,
    ORIGIN,
    RIGHT,
    UP,
    Arrow,
    Create,
    CurvedArrow,
    Dot,
    FadeIn,
    FadeOut,
    GrowFromCenter,
    GrowFromEdge,
    Indicate,
    LaggedStart,
    Line,
    MoveAlongPath,
    Rectangle,
    RoundedRectangle,
    Scene,
    Text,
    Transform,
    VGroup,
    Write,
    config,
    rate_functions,
)

# ── Palette (matches linkedin_architecture.png & linkedin_grpo_explainer.png) ──
BG = "#0F172A"
CARD_BG = "#1E293B"
DARK_PILL = "#0B1220"
TEXT_MAIN = "#F8FAFC"
TEXT_MUTED = "#94A3B8"
TEXT_SOFT = "#CBD5E1"

SKY = "#38BDF8"
VIOLET = "#A78BFA"
RED = "#F87171"
ORANGE = "#FB923C"
GREEN = "#4ADE80"
GOLD = "#FACC15"
BLUE = "#2563EB"
SLATE = "#64748B"

config.background_color = BG


# ── Reusable UI Helpers ────────────────────────────────────────────────────────
def make_header(eyebrow: str, title: str, accent: str = SKY) -> VGroup:
    eb = Text(eyebrow, font_size=18, weight=BOLD, color=accent)
    tt = Text(title, font_size=36, weight=BOLD, color=TEXT_MAIN)
    tt.next_to(eb, DOWN, buff=0.14)
    grp = VGroup(eb, tt).to_edge(UP, buff=0.38)
    return grp


def make_card(
    title: str,
    lines: list[str],
    accent: str,
    width: float = 3.6,
    height: float = 2.1,
    tag: str | None = None,
    title_size: int = 21,
    body_size: int = 16,
) -> VGroup:
    box = RoundedRectangle(
        corner_radius=0.18,
        width=width,
        height=height,
        stroke_color=accent,
        stroke_width=2.5,
        fill_color=CARD_BG,
        fill_opacity=1.0,
    )
    items = []
    if tag:
        t_tag = Text(tag, font_size=14, weight=BOLD, color=accent)
        items.append(t_tag)
    t_title = Text(title, font_size=title_size, weight=BOLD, color=accent if not tag else TEXT_MAIN)
    items.append(t_title)
    for ln in lines:
        items.append(Text(ln, font_size=body_size, color=TEXT_SOFT))

    content = VGroup(*items).arrange(DOWN, buff=0.14)
    if content.width > width - 0.36:
        content.scale_to_fit_width(width - 0.36)
    if content.height > height - 0.32:
        content.scale_to_fit_height(height - 0.32)
    content.move_to(box.get_center())
    return VGroup(box, content)


def make_pill(
    text: str,
    accent: str,
    fill: str = DARK_PILL,
    text_color: str = TEXT_MAIN,
    width: float = 3.2,
    height: float = 0.56,
    font_size: int = 17,
) -> VGroup:
    rect = RoundedRectangle(
        corner_radius=0.14,
        width=width,
        height=height,
        stroke_color=accent,
        stroke_width=2.0,
        fill_color=fill,
        fill_opacity=1.0,
    )
    lbl = Text(text, font_size=font_size, weight=BOLD, color=text_color)
    if lbl.width > width - 0.30:
        lbl.scale_to_fit_width(width - 0.30)
    lbl.move_to(rect.get_center())
    return VGroup(rect, lbl)


# ── Scene Builders (usable both standalone and inside full RLVRExplainer) ──────
def play_scene_1_hook(scene: Scene):
    """Scene 1 (0-6s): Hook — Can Python Train an AI?"""
    eyebrow = Text("MULTI-TURN RLVR POST-TRAINING", font_size=20, weight=BOLD, color=SKY)
    title = Text("Can Python Train an AI?", font_size=52, weight=BOLD, color=TEXT_MAIN)
    sub = Text("Teaching Qwen2.5-Coder-7B to debug itself from compiler tracebacks", font_size=22, color=TEXT_MUTED)
    hero = VGroup(eyebrow, title, sub).arrange(DOWN, buff=0.28).shift(UP * 0.85)

    p_human = make_pill("Human Labels", RED, fill="#2A1215", text_color="#FCA5A5", width=3.1, height=0.62, font_size=20)
    p_rm = make_pill("Learned Reward Model", RED, fill="#2A1215", text_color="#FCA5A5", width=3.7, height=0.62, font_size=20)
    old_row = VGroup(p_human, p_rm).arrange(RIGHT, buff=0.55).shift(DOWN * 1.15)

    strike1 = Line(p_human.get_left() + LEFT * 0.08, p_human.get_right() + RIGHT * 0.08, color=RED, stroke_width=4)
    strike2 = Line(p_rm.get_left() + LEFT * 0.08, p_rm.get_right() + RIGHT * 0.08, color=RED, stroke_width=4)

    python_judge = make_pill(
        ">>> Python Interpreter + Unit Tests = Reward",
        GREEN,
        fill="#0F2A1D",
        text_color="#86EFAC",
        width=7.6,
        height=0.72,
        font_size=22,
    ).shift(DOWN * 2.25)

    scene.play(FadeIn(eyebrow, shift=DOWN * 0.2), Write(title, run_time=1.1))
    scene.play(FadeIn(sub, shift=UP * 0.15), run_time=0.6)
    scene.play(LaggedStart(FadeIn(p_human, shift=UP * 0.2), FadeIn(p_rm, shift=UP * 0.2), lag_ratio=0.25), run_time=0.8)
    scene.play(Create(strike1), Create(strike2), run_time=0.5)
    scene.play(
        p_human.animate.set_opacity(0.35),
        p_rm.animate.set_opacity(0.35),
        FadeIn(python_judge, scale=0.92),
        run_time=0.8,
    )
    scene.wait(1.6)
    scene.play(FadeOut(*scene.mobjects), run_time=0.5)


def play_scene_2_problem(scene: Scene):
    """Scene 2 (6-14s): Why Static Fine-Tuning Breaks on Real Coding."""
    hdr = make_header("THE PROBLEM", "Why Normal Fine-Tuning Fails", RED)

    left_card = make_card(
        "Static SFT / RLHF",
        [
            "Copies fixed human answers",
            "Fragile learned reward judges",
            "Never runs code in real life",
        ],
        accent=SLATE,
        width=5.4,
        height=2.8,
        tag="OLD APPROACH",
    ).shift(LEFT * 3.1 + DOWN * 0.45)

    right_card = make_card(
        "Real Coding Reality",
        [
            "Turn 1 throws AssertionError",
            "Static model gets stuck",
            "No feedback loop to repair bugs",
        ],
        accent=RED,
        width=5.4,
        height=2.8,
        tag="THE BOTTLENECK",
    ).shift(RIGHT * 3.1 + DOWN * 0.45)

    err_pill = make_pill(
        "AssertionError: expected [4, 6], got [2, 3]",
        RED,
        fill="#3B0D11",
        text_color="#FCA5A5",
        width=6.8,
        height=0.62,
        font_size=18,
    ).shift(DOWN * 2.65)

    scene.play(FadeIn(hdr, shift=DOWN * 0.2), run_time=0.6)
    scene.play(FadeIn(left_card, shift=RIGHT * 0.3), run_time=0.8)
    scene.play(FadeIn(right_card, shift=LEFT * 0.3), run_time=0.8)
    scene.play(GrowFromCenter(err_pill), run_time=0.6)
    scene.play(Indicate(err_pill, color=RED, scale_factor=1.06), run_time=0.7)
    scene.wait(2.5)
    scene.play(FadeOut(*scene.mobjects), run_time=0.5)


def play_scene_3_sandbox_loop(scene: Scene):
    """Scene 3 (14-26s): Live Multi-Turn Self-Debugging Loop."""
    hdr = make_header("SCENE 01 • THE LOOP", "Write, Execute, Self-Correct", ORANGE)

    llm_box = make_card(
        "Qwen2.5-Coder-7B",
        ["4-bit QLoRA (r=16)", "BF16 on 1x L4 GPU", "<think> + Python"],
        accent=VIOLET,
        width=3.6,
        height=2.2,
    ).shift(LEFT * 4.3 + DOWN * 0.35)

    sandbox_box = make_card(
        "POSIX Sandbox",
        ["setuid / setgid drop", "RLIMIT mem / CPU / proc", "Isolated subprocess"],
        accent=RED,
        width=3.6,
        height=2.2,
    ).shift(ORIGIN + DOWN * 0.35)

    mdp_box = make_card(
        "Multi-Turn MDP",
        ["Up to 3 attempts", "Real error tracebacks", "Feeds back to model"],
        accent=ORANGE,
        width=3.6,
        height=2.2,
    ).shift(RIGHT * 4.3 + DOWN * 0.35)

    arr1 = Arrow(llm_box.get_right(), sandbox_box.get_left(), buff=0.14, color=TEXT_SOFT, stroke_width=3)
    arr2 = Arrow(sandbox_box.get_right(), mdp_box.get_left(), buff=0.14, color=TEXT_SOFT, stroke_width=3)
    lbl1 = Text("code", font_size=16, weight=BOLD, color=GOLD).next_to(arr1, UP, buff=0.12)
    lbl2 = Text("result", font_size=16, weight=BOLD, color=GOLD).next_to(arr2, UP, buff=0.12)

    # Overhead retry arc from MDP top back to LLM top (negative angle curves UPWARD when going right -> left)
    retry_arc = CurvedArrow(
        mdp_box.get_top() + UP * 0.08,
        llm_box.get_top() + UP * 0.08,
        angle=-0.38,
        color=ORANGE,
        stroke_width=3.2,
    )
    retry_lbl = Text("Turn 1 AssertionError  →  retry (up to 3 turns)", font_size=17, weight=BOLD, color=ORANGE)
    retry_lbl.next_to(retry_arc, UP, buff=0.12)

    status_t1 = make_pill(
        "Turn 1: FAIL — AssertionError on test #2",
        RED,
        fill="#3B0D11",
        text_color="#FCA5A5",
        width=6.4,
        height=0.58,
        font_size=18,
    ).shift(DOWN * 2.75)

    status_t2 = make_pill(
        "Turn 2: PASS ✓ — Bug repaired from traceback!",
        GREEN,
        fill="#0F2A1D",
        text_color="#86EFAC",
        width=6.4,
        height=0.58,
        font_size=18,
    ).shift(DOWN * 2.75)

    scene.play(FadeIn(hdr, shift=DOWN * 0.2), run_time=0.5)
    scene.play(
        LaggedStart(
            FadeIn(llm_box, shift=UP * 0.2),
            Create(arr1),
            FadeIn(lbl1),
            FadeIn(sandbox_box, shift=UP * 0.2),
            Create(arr2),
            FadeIn(lbl2),
            FadeIn(mdp_box, shift=UP * 0.2),
            lag_ratio=0.15,
        ),
        run_time=1.8,
    )

    # Packet 1: buggy code -> fail -> arc back
    pkt1 = Dot(radius=0.13, color=VIOLET).move_to(llm_box.get_right())
    scene.play(MoveAlongPath(pkt1, arr1), run_time=0.6)
    scene.play(Indicate(sandbox_box[0], color=RED), FadeIn(status_t1, shift=UP * 0.15), run_time=0.7)
    pkt1.set_color(RED)
    scene.play(MoveAlongPath(pkt1, arr2), run_time=0.5)
    scene.play(Create(retry_arc), FadeIn(retry_lbl), run_time=0.8)
    scene.play(MoveAlongPath(pkt1, retry_arc), run_time=1.0)
    scene.play(FadeOut(pkt1), Indicate(llm_box[0], color=GOLD), run_time=0.5)

    # Packet 2: fixed code -> PASS!
    pkt2 = Dot(radius=0.14, color=GREEN).move_to(llm_box.get_right())
    scene.play(MoveAlongPath(pkt2, arr1), run_time=0.6)
    scene.play(
        Indicate(sandbox_box[0], color=GREEN),
        Transform(status_t1, status_t2),
        run_time=0.8,
    )
    scene.play(FadeOut(pkt2), run_time=0.3)
    scene.wait(2.2)
    scene.play(FadeOut(*scene.mobjects), run_time=0.5)


def play_scene_4_rewards(scene: Scene):
    """Scene 4 (26-36s): 8-Tier Verifiable Reward Scorecard."""
    hdr = make_header("SCENE 02 • VERIFIABLE REWARD", "8-Tier Deterministic Scorecard", GREEN)

    c1 = make_card(
        "Tests × Coverage",
        ["Partial MBPP pass rate", "sys.settrace() hit lines", "Bounded 0.85–1.0× scale"],
        accent=GREEN,
        width=3.8,
        height=2.4,
        tag="TIERS 1–3",
    )
    c2 = make_card(
        "Speed & AST",
        ["<0.1s bonus (+0.5)", "Cyclomatic complexity", "Length regularization"],
        accent=SKY,
        width=3.8,
        height=2.4,
        tag="TIERS 4–5 & 8",
    )
    c3 = make_card(
        "Reasoning & Tests",
        ["HeuristicPRM on <think>", "Self-written assertions", "Format compliance (+0.2)"],
        accent=VIOLET,
        width=3.8,
        height=2.4,
        tag="TIERS 6–7",
    )
    row = VGroup(c1, c2, c3).arrange(RIGHT, buff=0.42).shift(UP * 0.1)

    # Animated green scan line sweeping across the 3 cards
    scanner = Line(UP * 1.45, DOWN * 1.25, color=GREEN, stroke_width=4).move_to(LEFT * 6.2 + UP * 0.1)

    score_pill = make_pill(
        "Total Verifiable Reward  =  +2.10  (Zero Learned Reward Model)",
        GREEN,
        fill="#0F2A1D",
        text_color="#86EFAC",
        width=8.6,
        height=0.68,
        font_size=21,
    ).shift(DOWN * 2.45)

    scene.play(FadeIn(hdr, shift=DOWN * 0.2), run_time=0.5)
    scene.play(LaggedStart(*[FadeIn(c, shift=UP * 0.25) for c in (c1, c2, c3)], lag_ratio=0.22), run_time=1.3)
    scene.play(FadeIn(scanner), run_time=0.2)
    scene.play(scanner.animate.move_to(RIGHT * 6.2 + UP * 0.1), run_time=1.4, rate_func=rate_functions.linear)
    scene.play(FadeOut(scanner), GrowFromCenter(score_pill), run_time=0.7)
    scene.wait(3.2)
    scene.play(FadeOut(*scene.mobjects), run_time=0.5)


def play_scene_5_grpo(scene: Scene):
    """Scene 5 (36-50s): Multi-Turn GRPO, Advantage Bars, -100 Masking & KL Anchor."""
    hdr = make_header("SCENE 03 • HOW GRPO LEARNS", "Group Advantages + -100 Token Masking", GOLD)

    # Left half: Diverging advantage bar chart for G=4 rollouts
    left_box = RoundedRectangle(
        corner_radius=0.18,
        width=6.0,
        height=4.3,
        stroke_color=GREEN,
        stroke_width=2.2,
        fill_color=CARD_BG,
        fill_opacity=1.0,
    ).shift(LEFT * 3.15 + DOWN * 0.25)

    l_title = Text("G = 4 Rollouts  →  Group Advantage", font_size=20, weight=BOLD, color=GREEN)
    l_title.move_to(left_box.get_top() + DOWN * 0.38)
    l_eq = Text("Aᵢ = (rᵢ − μ) / max(σ, 0.10)", font_size=18, color=TEXT_MAIN)
    l_eq.next_to(l_title, DOWN, buff=0.16)

    zero_x = left_box.get_center()[0] + 0.15
    zero_line = Line(
        [zero_x, left_box.get_bottom()[1] + 0.85, 0],
        [zero_x, left_box.get_top()[1] - 1.05, 0],
        color=TEXT_MUTED,
        stroke_width=2,
    )

    adv_data = [
        ("R1 (+2.10)", +1.03, GREEN),
        ("R2 (+1.80)", +0.79, GREEN),
        ("R3 (+0.40)", -0.34, RED),
        ("R4 (-1.00)", -1.48, RED),
    ]
    bars_group = VGroup()
    bar_labels = VGroup()
    bar_anims = []
    scale = 1.25

    for idx, (r_lbl, adv, col) in enumerate(adv_data):
        y = left_box.get_top()[1] - 1.38 - idx * 0.56
        w = abs(adv) * scale
        bar = Rectangle(width=w, height=0.34, fill_color=col, fill_opacity=0.92, stroke_width=0)
        if adv >= 0:
            bar.move_to(np.array([zero_x + w / 2, y, 0.0]))
            edge = LEFT
            val_txt = Text(f"+{adv:.2f} ↑", font_size=15, weight=BOLD, color="#86EFAC").next_to(bar, RIGHT, buff=0.10)
            name_txt = Text(r_lbl, font_size=14, color=TEXT_SOFT).next_to(np.array([zero_x, y, 0.0]), LEFT, buff=0.14)
        else:
            bar.move_to(np.array([zero_x - w / 2, y, 0.0]))
            edge = RIGHT
            val_txt = Text(f"↓ {adv:.2f}", font_size=15, weight=BOLD, color="#FCA5A5").next_to(bar, LEFT, buff=0.10)
            name_txt = Text(r_lbl, font_size=14, color=TEXT_SOFT).next_to(np.array([zero_x, y, 0.0]), RIGHT, buff=0.14)
        bars_group.add(bar)
        bar_labels.add(name_txt, val_txt)
        bar_anims.append(GrowFromEdge(bar, edge))

    dapo_note = Text("Noise-aware DAPO skips 4/4 ties  •  Grad accum ×4", font_size=13.5, color="#BBF7D0")
    dapo_note.move_to(left_box.get_bottom() + UP * 0.36)

    # Right half: -100 Token Masking + KL Tether
    right_box = RoundedRectangle(
        corner_radius=0.18,
        width=6.0,
        height=4.3,
        stroke_color=VIOLET,
        stroke_width=2.2,
        fill_color=CARD_BG,
        fill_opacity=1.0,
    ).shift(RIGHT * 3.15 + DOWN * 0.25)

    r_title = Text("Multi-Turn -100 Mask & KL Anchor", font_size=20, weight=BOLD, color=VIOLET)
    r_title.move_to(right_box.get_top() + DOWN * 0.38)

    tok_rows = [
        ("System + MBPP Prompt", "MASK = -100", SLATE, "#162033", TEXT_MUTED),
        ("Turn 1: <think> + code", "GRADIENT ON", VIOLET, "#3B0764", "#E9D5FF"),
        ("Sandbox Traceback", "MASK = -100", SLATE, "#162033", TEXT_MUTED),
        ("Turn 2: <think> + fix", "GRADIENT ON", VIOLET, "#3B0764", "#E9D5FF"),
    ]
    tok_group = VGroup()
    grad_pills = []
    for idx, (t_txt, m_txt, edge_c, fill_c, fg_c) in enumerate(tok_rows):
        y = right_box.get_top()[1] - 1.05 - idx * 0.62
        p_l = make_pill(t_txt, edge_c, fill=fill_c, text_color=fg_c, width=3.45, height=0.46, font_size=14)
        p_r = make_pill(m_txt, edge_c, fill=DARK_PILL if "MASK" in m_txt else "#4C1D95", text_color=fg_c, width=1.85, height=0.46, font_size=13)
        row_g = VGroup(p_l, p_r).arrange(RIGHT, buff=0.16).move_to([right_box.get_center()[0], y, 0])
        tok_group.add(row_g)
        if "GRADIENT" in m_txt:
            grad_pills.append(row_g)

    kl_pill = make_pill(
        "Schulman k3 KL Anchor (β=0.04)  •  KL < 0.025",
        GOLD,
        fill="#2A230D",
        text_color="#FDE68A",
        width=5.45,
        height=0.50,
        font_size=14,
    ).move_to(right_box.get_bottom() + UP * 0.45)

    scene.play(FadeIn(hdr, shift=DOWN * 0.2), run_time=0.5)
    scene.play(
        FadeIn(left_box), FadeIn(l_title), FadeIn(l_eq), Create(zero_line),
        FadeIn(right_box), FadeIn(r_title),
        run_time=0.9,
    )
    scene.play(LaggedStart(*bar_anims, lag_ratio=0.18), FadeIn(bar_labels), run_time=1.3)
    scene.play(FadeIn(dapo_note), run_time=0.4)
    scene.play(LaggedStart(*[FadeIn(r, shift=LEFT * 0.2) for r in tok_group], lag_ratio=0.18), run_time=1.2)
    scene.play(*[Indicate(gp, color=GOLD, scale_factor=1.04) for gp in grad_pills], run_time=0.8)
    scene.play(GrowFromCenter(kl_pill), run_time=0.6)
    scene.wait(4.2)
    scene.play(FadeOut(*scene.mobjects), run_time=0.5)


def play_scene_6_results(scene: Scene):
    """Scene 6 (50-59s): Before vs. After Held-Out MBPP Evaluation."""
    hdr = make_header("SCENE 04 • HELD-OUT RESULTS", "Qwen2.5-Coder-7B on 46 Unseen MBPP Tests", GREEN)

    # Left panel: Pass@3, Easy Pass@3, Format Compliance
    base_y = -2.05
    max_h = 3.1
    metrics = [
        ("Pass@1", 71.7, 69.6),
        ("Pass@3", 80.4, 80.4),
        ("Easy\nPass@3", 84.2, 86.8),
        ("Format", 100.0, 100.0),
    ]

    axis_left = Line([-5.8, base_y, 0], [0.8, base_y, 0], color=TEXT_MUTED, stroke_width=2)
    left_bars = []
    left_texts = VGroup()

    for i, (lbl, b_val, r_val) in enumerate(metrics):
        cx = -4.95 + i * 1.65
        bh = (b_val / 100.0) * max_h
        rh = (r_val / 100.0) * max_h
        b_bar = Rectangle(width=0.52, height=bh, fill_color=SLATE, fill_opacity=0.9, stroke_width=0)
        b_bar.move_to([cx - 0.30, base_y + bh / 2, 0])
        r_bar = Rectangle(width=0.52, height=rh, fill_color=BLUE, fill_opacity=0.95, stroke_width=0)
        r_bar.move_to([cx + 0.30, base_y + rh / 2, 0])
        left_bars.extend([b_bar, r_bar])

        t_b = Text(f"{b_val:.1f}%", font_size=13, color=TEXT_SOFT).next_to(b_bar, UP, buff=0.08)
        t_r = Text(f"{r_val:.1f}%", font_size=13, weight=BOLD, color=SKY).next_to(r_bar, UP, buff=0.08)
        t_x = Text(lbl, font_size=15, color=TEXT_MAIN).move_to([cx, base_y - 0.42, 0])
        left_texts.add(t_b, t_r, t_x)

    leg_b = VGroup(Rectangle(width=0.28, height=0.18, fill_color=SLATE, fill_opacity=1, stroke_width=0), Text("Base 7B", font_size=14, color=TEXT_SOFT)).arrange(RIGHT, buff=0.1)
    leg_r = VGroup(Rectangle(width=0.28, height=0.18, fill_color=BLUE, fill_opacity=1, stroke_width=0), Text("RLVR (200 steps)", font_size=14, color=SKY)).arrange(RIGHT, buff=0.1)
    legend = VGroup(leg_b, leg_r).arrange(RIGHT, buff=0.4).move_to([-2.5, 1.85, 0])

    # Right panel: Big Self-Correction Lift spotlight card
    lift_card = RoundedRectangle(
        corner_radius=0.20,
        width=4.4,
        height=4.0,
        stroke_color=GREEN,
        stroke_width=2.6,
        fill_color=CARD_BG,
        fill_opacity=1.0,
    ).shift(RIGHT * 3.8 + DOWN * 0.25)

    lc_eyebrow = Text("SELF-CORRECTION LIFT", font_size=16, weight=BOLD, color=GREEN).move_to(lift_card.get_top() + DOWN * 0.42)
    lc_sub = Text("Problems fixed on Turns 2–3", font_size=15, color=TEXT_MUTED).next_to(lc_eyebrow, DOWN, buff=0.12)

    lift_axis = Line([2.1, -1.65, 0], [5.5, -1.65, 0], color=TEXT_MUTED, stroke_width=2)
    lb1 = Rectangle(width=0.95, height=1.55, fill_color=SLATE, fill_opacity=0.9, stroke_width=0).move_to([2.95, -1.65 + 1.55 / 2, 0])
    lb2 = Rectangle(width=0.95, height=1.95, fill_color=GREEN, fill_opacity=0.95, stroke_width=0).move_to([4.65, -1.65 + 1.95 / 2, 0])
    lt1 = Text("+8.7 pts\n(4 fixed)", font_size=14, color=TEXT_SOFT).next_to(lb1, UP, buff=0.10)
    lt2 = Text("+10.9 pts\n(5 fixed)", font_size=15, weight=BOLD, color="#86EFAC").next_to(lb2, UP, buff=0.10)
    lx1 = Text("Base", font_size=15, color=TEXT_SOFT).next_to(lb1, DOWN, buff=0.16)
    lx2 = Text("RLVR", font_size=15, weight=BOLD, color=GREEN).next_to(lb2, DOWN, buff=0.16)

    footer = Text("Greedy decoding (temp=0) • 200 steps / 45 GRPO updates on 1× NVIDIA L4 (22 GB) • Zero reward hacking",
                  font_size=14, color=TEXT_MUTED).to_edge(DOWN, buff=0.25)

    scene.play(FadeIn(hdr, shift=DOWN * 0.2), run_time=0.5)
    scene.play(Create(axis_left), FadeIn(legend), FadeIn(lift_card), FadeIn(lc_eyebrow), FadeIn(lc_sub), Create(lift_axis), run_time=0.7)
    scene.play(
        LaggedStart(*[GrowFromEdge(b, DOWN) for b in left_bars], lag_ratio=0.08),
        GrowFromEdge(lb1, DOWN),
        GrowFromEdge(lb2, DOWN),
        run_time=1.3,
    )
    scene.play(FadeIn(left_texts), FadeIn(lt1), FadeIn(lt2), FadeIn(lx1), FadeIn(lx2), FadeIn(footer), run_time=0.6)
    scene.play(Indicate(lb2, color=GOLD, scale_factor=1.06), run_time=0.7)
    scene.wait(3.2)
    scene.play(FadeOut(*scene.mobjects), run_time=0.5)


def play_scene_7_cta(scene: Scene):
    """Scene 7 (59-66s): Open Source Links & Outro."""
    eyebrow = Text("OPEN SOURCE CODE & WEIGHTS", font_size=20, weight=BOLD, color=SKY)
    title = Text("Explore the Repo & 7B Adapters", font_size=44, weight=BOLD, color=TEXT_MAIN)
    sub = Text("Custom Multi-Turn GRPO • POSIX Sandbox • 1-Click Colab Pro Notebook", font_size=20, color=TEXT_MUTED)
    top = VGroup(eyebrow, title, sub).arrange(DOWN, buff=0.24).shift(UP * 1.1)

    gh = make_pill(
        "GitHub:  github.com/yuviiitm26/rlvr-project  (iterations)",
        SKY,
        fill=CARD_BG,
        text_color=TEXT_MAIN,
        width=9.2,
        height=0.74,
        font_size=20,
    ).shift(DOWN * 0.75)

    hf = make_pill(
        "Hugging Face:  huggingface.co/yuviiitm/qwen2.5-coder-7b-rlvr-grpo-lora",
        GOLD,
        fill=CARD_BG,
        text_color="#FDE68A",
        width=10.4,
        height=0.74,
        font_size=19,
    ).shift(DOWN * 1.85)

    scene.play(FadeIn(eyebrow, shift=DOWN * 0.15), Write(title, run_time=1.0), FadeIn(sub, shift=UP * 0.15))
    scene.play(FadeIn(gh, shift=UP * 0.25), run_time=0.6)
    scene.play(FadeIn(hf, shift=UP * 0.25), run_time=0.6)
    scene.wait(3.0)
    scene.play(FadeOut(*scene.mobjects), run_time=0.6)


# ── Master Full Explainer Scene (~60-65s) ──────────────────────────────────────
class RLVRExplainer(Scene):
    def construct(self):
        play_scene_1_hook(self)
        play_scene_2_problem(self)
        play_scene_3_sandbox_loop(self)
        play_scene_4_rewards(self)
        play_scene_5_grpo(self)
        play_scene_6_results(self)
        play_scene_7_cta(self)


# ── Optional Standalone Scene Classes (render any beat individually) ───────────
class Scene1_Hook(Scene):
    def construct(self):
        play_scene_1_hook(self)


class Scene2_Problem(Scene):
    def construct(self):
        play_scene_2_problem(self)


class Scene3_SandboxLoop(Scene):
    def construct(self):
        play_scene_3_sandbox_loop(self)


class Scene4_Rewards(Scene):
    def construct(self):
        play_scene_4_rewards(self)


class Scene5_GRPO(Scene):
    def construct(self):
        play_scene_5_grpo(self)


class Scene6_Results(Scene):
    def construct(self):
        play_scene_6_results(self)


class Scene7_CTA(Scene):
    def construct(self):
        play_scene_7_cta(self)
