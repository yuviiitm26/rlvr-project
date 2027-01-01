"""
Lightweight Experiment Telemetry Logger for RLVR.

Always writes structured JSON Lines to `<output_dir>/metrics.jsonl` (zero extra
dependencies), and optionally streams metrics to Weights & Biases (`--wandb`)
and/or TensorBoard (`--tensorboard`) when installed.
"""

import json
import os
import time
from typing import Any, Dict, Optional


class TelemetryLogger:
    """
    Unified metrics logger supporting JSONL (always on) + optional W&B / TensorBoard.

    Usage:
        logger = TelemetryLogger(output_dir="./out", use_wandb=True, config=vars(args))
        logger.log({"reward/mean": 1.42, "rollout/solve_rate": 0.75}, step=10)
        logger.close()
    """

    def __init__(
        self,
        output_dir: str,
        use_wandb: bool = False,
        use_tensorboard: bool = False,
        wandb_project: str = "rlvr-grpo",
        run_name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.jsonl_path = os.path.join(self.output_dir, "metrics.jsonl")

        self._wandb = None
        self._tb_writer = None

        if use_wandb:
            try:
                import wandb  # type: ignore

                wandb.init(
                    project=wandb_project,
                    name=run_name,
                    config=config or {},
                )
                self._wandb = wandb
                print(f"[Telemetry] Weights & Biases enabled (project={wandb_project})")
            except ImportError:
                print(
                    "[Telemetry] Warning: --wandb requested but `wandb` is not installed. "
                    "Install with `pip install wandb`. Continuing with metrics.jsonl."
                )
            except Exception as exc:
                print(
                    f"[Telemetry] Warning: Failed to initialize W&B ({exc}). "
                    "Continuing with metrics.jsonl."
                )

        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter  # type: ignore

                tb_dir = os.path.join(self.output_dir, "tensorboard")
                self._tb_writer = SummaryWriter(log_dir=tb_dir)
                print(f"[Telemetry] TensorBoard enabled (log_dir={tb_dir})")
            except ImportError:
                print(
                    "[Telemetry] Warning: --tensorboard requested but `tensorboard` is not installed. "
                    "Install with `pip install tensorboard`. Continuing with metrics.jsonl."
                )
            except Exception as exc:
                print(
                    f"[Telemetry] Warning: Failed to initialize TensorBoard ({exc}). "
                    "Continuing with metrics.jsonl."
                )

    def log(self, metrics: Dict[str, Any], step: int) -> None:
        """Record a dictionary of scalar metrics at `step`."""
        record = {"step": step, "timestamp": round(time.time(), 3)}
        scalar_metrics: Dict[str, float] = {}

        for key, value in metrics.items():
            record[key] = value
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                scalar_metrics[key] = float(value)
            elif isinstance(value, bool):
                scalar_metrics[key] = float(int(value))

        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        if self._wandb is not None:
            try:
                self._wandb.log(scalar_metrics, step=step)
            except Exception:
                pass

        if self._tb_writer is not None:
            try:
                for key, val in scalar_metrics.items():
                    self._tb_writer.add_scalar(key, val, global_step=step)
            except Exception:
                pass

    def close(self) -> None:
        """Flush and close any active remote/local logging backends."""
        if self._tb_writer is not None:
            try:
                self._tb_writer.flush()
                self._tb_writer.close()
            except Exception:
                pass
            self._tb_writer = None

        if self._wandb is not None:
            try:
                self._wandb.finish()
            except Exception:
                pass
            self._wandb = None
