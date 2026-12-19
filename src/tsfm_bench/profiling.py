"""Profiling (latency, throughput, memory): SKELETON.

To do: measure under identical conditions for the three models, following the Timestral
paper (median latency over N runs after warm-up, batch 1, CPU with 1 and 8 threads, and
GPU with a large batch; context 2048, horizon 96), and record the machine, PyTorch
version and dtype in results/profiling/.
"""

from __future__ import annotations


def profile_latency(model, series, horizon, n_runs: int = 50, warmup: int = 5):
    raise NotImplementedError("Profiling not implemented yet.")
