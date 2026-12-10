"""Optional CUDA dispatch for neural mappings and metrics."""

from contextlib import contextmanager
from threading import RLock

import numpy as np


_CUDA_LOCK = RLock()


def resolve_device(device="auto"):
    """Use CUDA when available, or require the CPU/CUDA device requested."""
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be 'auto', 'cpu', or 'cuda'")
    if device == "cpu":
        return device
    try:
        import torch
    except (ImportError, OSError):
        pass
    else:
        if torch.cuda.is_available():
            return "cuda"
    if device == "cuda":
        raise RuntimeError("device='cuda' requires CUDA-enabled PyTorch and an accessible GPU")
    return "cpu"


@contextmanager
def cuda_context():
    """Use full float32/float64 matmul precision and restore PyTorch settings."""
    import torch

    with _CUDA_LOCK, torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            yield torch
        finally:
            torch.set_float32_matmul_precision(previous)


@contextmanager
def array_context(device):
    if device == "cuda":
        with cuda_context() as torch:
            yield torch
    else:
        yield np
