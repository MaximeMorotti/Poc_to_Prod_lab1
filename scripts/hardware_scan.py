"""Hardware scan: adapts BERT Model training to the machine it runs on.

Picks the best device (CUDA -> Intel XPU -> Apple MPS -> CPU), the BERT variant, a batch size
from GPU memory or RAM, the CPU thread count and the mixed-precision setting, and prints them.

Usage: uv run scripts/hardware_scan.py
"""

import os
from dataclasses import dataclass

import psutil
import torch

GIB = 1024**3

LARGE_BERT = "bert-base-uncased"
SMALL_BERT = "distilbert-base-uncased"
# Memory budget per Title in a training batch. A 32-token Title costs far less: the budgets keep
# a wide safety margin. Shared memory (CPU, Apple MPS) also holds the OS and other programs.
DEDICATED_GPU_GIB_PER_TITLE = 1 / 16
SHARED_MEMORY_GIB_PER_TITLE = 6 / 16
MIN_BATCH_SIZE = 8
MAX_BATCH_SIZE = 128

# Devices with their own memory, queried through torch.<device>.get_device_properties.
DEDICATED_GPUS = ("cuda", "xpu")


@dataclass(frozen=True)
class HardwareProfile:
    """The training settings chosen by the hardware scan, consumed by BERT Model training."""

    device: str  # "cuda", "xpu", "mps" or "cpu"
    device_name: str
    memory_gib: float  # dedicated GPU memory, or total RAM when memory is shared
    bert_variant: str
    batch_size: int
    cpu_threads: int
    mixed_precision: str | None  # "fp16", "bf16", or None when disabled

    def describe(self) -> str:
        memory_kind = "GPU memory" if self.device in DEDICATED_GPUS else "RAM"
        return "\n".join(
            [
                "Hardware scan",
                f"  Device:          {self.device} ({self.device_name})",
                f"  {memory_kind + ':':<17}{self.memory_gib:.1f} GiB",
                f"  BERT variant:    {self.bert_variant}",
                f"  Batch size:      {self.batch_size}",
                f"  CPU threads:     {self.cpu_threads}",
                f"  Mixed precision: {self.mixed_precision or 'off'}",
            ]
        )


def detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def device_name_and_memory_gib(device: str) -> tuple[str, float]:
    if device in DEDICATED_GPUS:
        properties = getattr(torch, device).get_device_properties(0)
        return properties.name, properties.total_memory / GIB
    # Total, not currently free, RAM: the batch size must not depend on what else is running.
    return ("Apple GPU" if device == "mps" else "CPU"), psutil.virtual_memory().total / GIB


def batch_size_for(memory_gib: float, gib_per_title: float) -> int:
    """Largest power of two that fits the memory budget, within [MIN_BATCH_SIZE, MAX_BATCH_SIZE]."""
    batch_size = MIN_BATCH_SIZE
    while batch_size * 2 <= MAX_BATCH_SIZE and batch_size * 2 * gib_per_title <= memory_gib:
        batch_size *= 2
    return batch_size


def mixed_precision_for(device: str) -> str | None:
    if device == "cuda":
        # Without including_emulation=False, GPUs with no native bf16 (T4, sm_75) report True and
        # run bf16 emulated: slower than fp16.
        return "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"
    return None


def scan_hardware() -> HardwareProfile:
    device = detect_device()
    device_name, memory_gib = device_name_and_memory_gib(device)
    gib_per_title = DEDICATED_GPU_GIB_PER_TITLE if device in DEDICATED_GPUS else SHARED_MEMORY_GIB_PER_TITLE
    return HardwareProfile(
        device=device,
        device_name=device_name,
        memory_gib=memory_gib,
        bert_variant=LARGE_BERT if device == "cuda" else SMALL_BERT,
        batch_size=batch_size_for(memory_gib, gib_per_title),
        cpu_threads=os.process_cpu_count() or 1,
        mixed_precision=mixed_precision_for(device),
    )


def apply_hardware_profile(profile: HardwareProfile) -> None:
    """Configure torch for the scanned hardware; BERT Model training calls it before training."""
    torch.set_num_threads(profile.cpu_threads)


def main() -> None:
    profile = scan_hardware()
    apply_hardware_profile(profile)
    print(profile.describe())


if __name__ == "__main__":
    main()
