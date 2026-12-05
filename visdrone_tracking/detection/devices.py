"""Optional PyTorch setup and device selection for person detection."""

import os
import sys


class TorchRuntime:
    """Configure PyTorch before import and resolve CPU, CUDA, or Apple MPS."""

    @staticmethod
    def load():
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
        torch = cls.load()
        if torch is None:
            raise RuntimeError("Ultralytics needs PyTorch. Install torch, torchvision, and ultralytics in this kernel.")
        device = str(requested).strip().lower()
        if device == "cpu":
            return "cpu"
        mps = getattr(torch.backends, "mps", None)
        mps_available = mps is not None and mps.is_available()
        if device == "auto":
            if torch.cuda.is_available():
                return "0"
            return "mps" if mps_available else "cpu"
        if device in ("mps", "mps:0"):
            if not mps_available:
                raise RuntimeError("MPS is unavailable in this kernel. On Apple Silicon, use a native arm64 PyTorch kernel or set device='auto' for CPU fallback.")
            return "mps"
        if not torch.cuda.is_available():
            raise RuntimeError(f"Device {requested!r} requires CUDA. Set device='auto', 'mps', or 'cpu'.")
        return device
