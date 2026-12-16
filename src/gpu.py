"""Explicit device checks for PyTorch training and inference."""
import torch


def check_gpu():
    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError("NVIDIA CUDA device required")
    name = torch.cuda.get_device_name()
    if "NVIDIA" not in name:
        raise RuntimeError(f"Expected an NVIDIA GPU, found {name}")
    torch.cuda.reset_peak_memory_stats()
    print(f"cuda:{torch.cuda.current_device()} {name}, CUDA {torch.version.cuda}")


def training_memory(params):
    tensors = [p for p in params if p.requires_grad]
    if not tensors or not all(p.is_cuda and p.grad is not None and p.grad.is_cuda for p in tensors):
        raise RuntimeError("Missing or non-CUDA gradient")
    print("Parameters and gradients on", tensors[0].device, "peak allocated GiB",
          round(torch.cuda.max_memory_allocated()/2**30, 3))
