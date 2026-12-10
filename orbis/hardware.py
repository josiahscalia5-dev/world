"""Hardware detection used for backend selection and cost estimation."""

from __future__ import annotations

import os
import platform
from dataclasses import asdict, dataclass

import torch


@dataclass
class HardwareProfile:
    device: str
    cpu_threads: int
    ram_gb: float
    gpu_name: str | None
    vram_gb: float | None
    bf16_cpu: bool

    def to_dict(self):
        return asdict(self)


def _ram_gb() -> float:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return 8.0


def detect(prefer: str | None = None) -> HardwareProfile:
    dev = prefer or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    gpu, vram = None, None
    if dev == "cuda":
        p = torch.cuda.get_device_properties(0)
        gpu, vram = p.name, p.total_memory / 1024**3
    flags = ""
    if platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo") as f:
                flags = f.read(20000)
        except OSError:
            pass
    bf16 = ("avx512_bf16" in flags) or ("amx_bf16" in flags)
    threads = int(os.environ.get("ORBIS_THREADS", os.cpu_count() or 4))
    torch.set_num_threads(threads)
    return HardwareProfile(dev, threads, round(_ram_gb(), 1), gpu, vram, bf16)
