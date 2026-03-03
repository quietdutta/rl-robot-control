"""
Lightweight scalar logger with optional TensorBoard backend.

Falls back gracefully when TensorBoard is not installed so that the
rest of the training code does not need to handle import errors.
All metrics are also written to a JSON file at the end of training
for offline analysis.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class TrainingLogger:
    """Log scalar training metrics to JSON and optionally TensorBoard.

    Args:
        log_dir:          Directory for log files and TensorBoard events.
        use_tensorboard:  Attempt to initialise a TensorBoard SummaryWriter.
    """

    def __init__(
        self,
        log_dir: str = "logs",
        use_tensorboard: bool = True,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # tag → list of (step, value) tuples
        self._scalars: Dict[str, List[Tuple[int, float]]] = {}
        self._writer = None

        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter  # type: ignore
                self._writer = SummaryWriter(log_dir=str(self.log_dir))
                print(
                    f"TensorBoard logging active.  "
                    f"Run: tensorboard --logdir={self.log_dir}"
                )
            except ImportError:
                print(
                    "tensorboard not found - install it for interactive plots.  "
                    "Metrics will still be saved to JSON."
                )

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        """Record a scalar value at a given training step.

        Args:
            tag:   Metric identifier, e.g. ``"train/policy_loss"``.
            value: Scalar value to record.
            step:  Global environment step at which this was measured.
        """
        self._scalars.setdefault(tag, []).append((step, value))
        if self._writer is not None:
            self._writer.add_scalar(tag, value, step)

    def get_series(
        self, tag: str
    ) -> Optional[Tuple[List[int], List[float]]]:
        """Retrieve a logged series as (steps, values) lists.

        Returns ``None`` if the tag has never been logged.
        """
        if tag not in self._scalars:
            return None
        steps, values = zip(*self._scalars[tag])
        return list(steps), list(values)

    def save_json(self, filename: str = "training_log.json") -> None:
        """Write all logged metrics to a JSON file."""
        out = {tag: list(pairs) for tag, pairs in self._scalars.items()}
        with open(self.log_dir / filename, "w") as fh:
            json.dump(out, fh, indent=2)

    def close(self) -> None:
        """Flush the TensorBoard writer and serialise metrics to JSON."""
        self.save_json()
        if self._writer is not None:
            self._writer.close()
