"""Print the PyTorch build and run a small matmul on the training device."""

import time

import torch

from fraud_detection.common.device import get_device


def main() -> None:
    device = get_device()
    print(f"torch {torch.__version__} | CUDA build {torch.version.cuda} | device {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    a = torch.randn(4096, 4096, device=device)
    b = torch.randn(4096, 4096, device=device)
    torch.matmul(a, b)  # warm-up
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(10):
        torch.matmul(a, b)
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"10 x 4096^2 matmul: {(time.perf_counter() - start) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
