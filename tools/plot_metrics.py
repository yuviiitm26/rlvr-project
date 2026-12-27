import re
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt


def parse_training_log(log_file: str):
    with open(log_file, "r", encoding="utf-8") as f:
        text = f.read()

    step_re = re.compile(
        r"--- Epoch (\d+) \| Step (\d+) \| Phase (\d+) \(([^)]+)\) \| ID: ([^\s]+) ---\n"
        r"((?:(?!--- Epoch).)*)",
        re.DOTALL,
    )

    steps, phases, mean_rewards, solved_flags, losses, kls, lrs = [], [], [], [], [], [], []
    for match in step_re.finditer(text):
        _, step, phase, _, _, body = match.groups()
        rollouts = re.findall(
            r"Rollout \d+:\s*\d+\s*turns\s*\|\s*Reward:\s*([-\d.]+)\s*\|\s*(SOLVED|FAILED)",
            body,
        )
        grpo = re.search(
            r"\[GRPO[^\]]*\]\s*Loss:\s*([-\d.]+)\s*\|\s*KL:\s*([-\d.]+)(?:\s*\|\s*LR:\s*([-\d.eE+]+))?",
            body,
        )
        if not grpo or not rollouts:
            continue

        rewards = [float(r) for r, _ in rollouts]
        steps.append(int(step))
        phases.append(int(phase))
        mean_rewards.append(float(np.mean(rewards)))
        solved_flags.append(1.0 if any(s == "SOLVED" for _, s in rollouts) else 0.0)
        losses.append(float(grpo.group(1)))
        kls.append(float(grpo.group(2)))
        lrs.append(float(grpo.group(3)) if grpo.group(3) else np.nan)

    model_match = re.search(r"Model:\s*([^\s|]+)", text)
    detected_model = model_match.group(1).split("/")[-1].replace("-bnb-4bit", "") if model_match else "RLVR"

    return {
        "model": detected_model,
        "steps": np.array(steps),
        "phases": np.array(phases),
        "mean_rewards": np.array(mean_rewards),
        "solved_flags": np.array(solved_flags),
        "losses": np.array(losses),
        "kls": np.array(kls),
        "lrs": np.array(lrs),
    }


def rolling_mean(arr: np.ndarray, window: int = 15) -> np.ndarray:
    if len(arr) < window:
        return arr
    # Trailing moving average avoids artificial zero-padding drop-off at edges
    out = np.empty_like(arr, dtype=float)
    for i in range(len(arr)):
        start = max(0, i - window + 1)
        out[i] = np.mean(arr[start : i + 1])
    return out


def main():
    parser = argparse.ArgumentParser(description="Plot RLVR GRPO training telemetry logs.")
    parser.add_argument("--log_file", type=str, default="training_logs.txt", help="Path to training stdout log")
    parser.add_argument("--output", type=str, default="docs/phase7_training_metrics.png", help="Output PNG path")
    parser.add_argument("--window", type=int, default=15, help="Rolling average window size")
    parser.add_argument("--model_label", type=str, default=None, help="Optional model name override for plot title")
    args = parser.parse_args()

    if not os.path.exists(args.log_file):
        print(f"Log file '{args.log_file}' not found.")
        return

    data = parse_training_log(args.log_file)
    steps = data["steps"]
    if len(steps) == 0:
        print("No GRPO metrics found in the log file.")
        return

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    # Identify curriculum phase transitions with accurate target phase numbers
    phase_changes = [
        (int(steps[i]), int(data["phases"][i]))
        for i in range(1, len(steps))
        if data["phases"][i] != data["phases"][i - 1]
    ]
    phase_labels = {1: "Phase 1\n(Easy)", 2: "Phase 2\n(Easy+Med)", 3: "Phase 3\n(All)"}
    model_title = args.model_label or data.get("model", "RLVR")

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        f"RLVR Training Telemetry ({model_title} + GRPO, Steps {int(steps[0])}–{int(steps[-1])})",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    def mark_phases(ax, label_y_frac=0.90):
        for pc, target_phase in phase_changes:
            ax.axvline(pc, color="#6b7280", linestyle=":", linewidth=1.3, alpha=0.9)
            ymin, ymax = ax.get_ylim()
            ax.text(
                pc + 2,
                ymin + (ymax - ymin) * label_y_frac,
                phase_labels.get(target_phase, f"Phase {target_phase}"),
                fontsize=8,
                color="#374151",
                va="top",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.75),
            )

    # 1. Mean Rollout Reward
    ax = axes[0, 0]
    ax.plot(steps, data["mean_rewards"], color="#93c5fd", linewidth=0.9, alpha=0.7, label="Per-step mean")
    ax.plot(
        steps,
        rolling_mean(data["mean_rewards"], args.window),
        color="#1d4ed8",
        linewidth=2.2,
        label=f"{args.window}-step rolling mean",
    )
    ax.axhline(0, color="#9ca3af", linewidth=0.9, linestyle="--")
    ax.set_title("Mean Verifiable Reward (8-Tier Scorecard)", fontweight="bold")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Mean Rollout Reward")
    ax.legend(loc="lower right", fontsize=9)
    mark_phases(ax)

    # 2. KL Divergence
    ax = axes[0, 1]
    ax.plot(steps, data["kls"], color="#7c3aed", linewidth=1.2, alpha=0.65, label="KL (k3 est.)")
    ax.plot(
        steps,
        rolling_mean(data["kls"], args.window),
        color="#4c1d95",
        linewidth=2.2,
        label=f"{args.window}-step rolling mean",
    )
    ax.set_title("Policy Drift (KL Divergence vs. Reference)", fontweight="bold")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("KL Divergence")
    ax.legend(loc="upper left", fontsize=9)
    mark_phases(ax)

    # 3. GRPO Clipped Surrogate Loss
    ax = axes[1, 0]
    ax.plot(steps, data["losses"], color="#fca5a5", linewidth=0.9, alpha=0.8, label="Per-step loss")
    ax.plot(
        steps,
        rolling_mean(data["losses"], args.window),
        color="#b91c1c",
        linewidth=2.2,
        label=f"{args.window}-step rolling mean",
    )
    ax.axhline(0, color="#9ca3af", linewidth=0.9, linestyle="--")
    ax.set_title("GRPO Clipped Surrogate Loss", fontweight="bold")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Policy Loss")
    ax.legend(loc="lower left", fontsize=9)
    mark_phases(ax)

    # 4. Learning Rate Schedule
    ax = axes[1, 1]
    valid_lr = ~np.isnan(data["lrs"])
    if np.any(valid_lr):
        ax.plot(steps[valid_lr], data["lrs"][valid_lr] * 1e5, color="#059669", linewidth=2.4)
        ax.set_title("Learning Rate (Linear Warmup + Cosine Decay)", fontweight="bold")
        ax.set_ylabel("Learning Rate (×1e-5)")
    else:
        ax.text(0.5, 0.5, "LR not logged in this file", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Learning Rate Schedule", fontweight="bold")
    ax.set_xlabel("Training Step")
    mark_phases(ax, label_y_frac=0.25)

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    plt.savefig(args.output, dpi=200, bbox_inches="tight")
    print(f"Successfully generated telemetry graphs at: {args.output}")


if __name__ == "__main__":
    main()
