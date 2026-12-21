import torch
import numpy as np
import random


def seed_all(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def print_device_info() -> None:
    print(f"PyTorch: {torch.__version__}")

    if not torch.cuda.is_available():
        print("Device: CPU")
        return

    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)

    print(f"GPU: {props.name}")
    print(f"VRAM: {props.total_memory / 1024**3:.2f} GiB")
    print(f"Compute capability: {props.major}.{props.minor}")
    print(f"CUDA: {torch.version.cuda}")
    print(f"cuDNN: {torch.backends.cudnn.version()}")
    print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")
