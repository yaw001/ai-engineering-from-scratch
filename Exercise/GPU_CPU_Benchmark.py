import platform
import subprocess
import time

import torch

size = 5000


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def benchmark_matmul(a: torch.Tensor, b: torch.Tensor, device: str) -> float:
    if device != "cpu":
        a = a.to(device)
        b = b.to(device)

    sync(device)
    start = time.time()
    _ = a @ b
    sync(device)
    return time.time() - start


def system_ram_gb() -> float | None:
    try:
        if platform.system() == "Darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)
            return int(out.strip()) / 1e9
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024 / 1e9
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return None


def estimate_max_params_fp16(memory_gb: float, usable_fraction: float = 0.5) -> int:
    """Rule of thumb: 2 bytes per parameter in fp16 (weights only, no activations)."""
    usable_bytes = memory_gb * usable_fraction * 1e9
    return int(usable_bytes / 2)


print(f"Platform: {platform.machine()} | PyTorch {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"MPS available: {torch.backends.mps.is_available()}")
print()

a = torch.randn(size, size)
b = torch.randn(size, size)

cpu_time = benchmark_matmul(a, b, "cpu")
print(f"CPU:  {cpu_time:.3f}s")

if torch.cuda.is_available():
    gpu_time = benchmark_matmul(a, b, "cuda")
    props = torch.cuda.get_device_properties(0)
    mem_gb = props.total_memory / 1e9
    print(f"GPU (CUDA): {gpu_time:.3f}s  [{props.name}, {mem_gb:.1f} GB VRAM]")
    print(f"Speedup: {cpu_time / gpu_time:.1f}x")
    budget_gb = mem_gb
    label = "CUDA VRAM"
elif torch.backends.mps.is_available():
    gpu_time = benchmark_matmul(a, b, "mps")
    print(f"GPU (MPS):  {gpu_time:.3f}s  [Apple Silicon unified memory]")
    print(f"Speedup: {cpu_time / gpu_time:.1f}x")
    budget_gb = system_ram_gb()
    label = "unified RAM (shared CPU+GPU)"
else:
    print("No GPU backend available (no CUDA or MPS).")
    print("Run this notebook on Google Colab for an NVIDIA GPU comparison.")
    budget_gb = None
    label = ""

if budget_gb is not None:
    print()
    print(f"Memory budget ({label}): ~{budget_gb:.1f} GB total")
    for frac, note in [(0.5, "conservative"), (0.7, "optimistic")]:
        params = estimate_max_params_fp16(budget_gb, frac)
        print(
            f"  fp16 weights only @ {int(frac * 100)}% usable ({note}): "
            f"~{params / 1e9:.1f}B parameters (~{params / 1e6:.0f}M)"
        )
    print("  (Real training needs much more room for activations and optimizer state.)")
