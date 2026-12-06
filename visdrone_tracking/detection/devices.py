"""Optional PyTorch setup and device selection for person detection."""

import os
import sys


class TorchRuntime:
    """Configure PyTorch before import and resolve CPU, CUDA, or Apple MPS."""

    @staticmethod
    def load():
        """Import PyTorch lazily, enabling macOS MPS CPU fallback if applicable.

        Returns:
            The imported ``torch`` module, or ``None`` if PyTorch is not installed.
        """
        if sys.platform == "darwin":
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        try:
            import torch

            return torch
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            return None

    @classmethod
    def resolve_device(cls, requested):
        """Resolve a configured device string into an Ultralytics-compatible target.

        Priority for ``"auto"`` is CUDA (``"0"``), then Apple Metal (``"mps"``),
        then CPU (``"cpu"``).

        Args:
            requested: Device identifier such as ``"auto"``, ``"cpu"``, ``"mps"``,
                ``"0"``, or ``"cuda:0"``.

        Returns:
            Normalized device string for Ultralytics inference.

        Raises:
            RuntimeError: If PyTorch is missing or the requested accelerator is
                unavailable.
        """
        torch = cls.load()
        if torch is None:
            raise RuntimeError(
                "Ultralytics needs PyTorch. Install torch, torchvision, and "
                "ultralytics in this kernel."
            )

        device = str(requested).strip().lower()
        if device == "cpu":
            return "cpu"

        mps_backend = getattr(torch.backends, "mps", None)
        mps_available = mps_backend is not None and mps_backend.is_available()

        if device == "auto":
            if torch.cuda.is_available():
                return "0"
            return "mps" if mps_available else "cpu"

        if device in ("mps", "mps:0"):
            if not mps_available:
                raise RuntimeError(
                    "MPS is unavailable in this kernel. On Apple Silicon, use a "
                    "native arm64 PyTorch kernel or set device='auto' for CPU fallback."
                )
            return "mps"

        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Device {requested!r} requires CUDA. Set device='auto', 'mps', or 'cpu'."
            )
        return device
