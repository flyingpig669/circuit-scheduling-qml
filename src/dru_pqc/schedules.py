"""Parameterized Non-Uniform Data Re-uploading (DRU) Schedules.

Every schedule in SCHEDULES_8_8 strictly conserves:
  - total data re-uploading layers R = sum(u_m) = 8
  - total entangling variational blocks B = sum(b_m) = 8
  - total 2-qubit gates, total trainable parameters, and theoretical Fourier support.
"""
from typing import List, Tuple
import numpy as np


def _hamilton_apportion(total: int, weights: np.ndarray, min_val: int = 1) -> List[int]:
    m = len(weights)
    assert total >= m * min_val
    rem = total - m * min_val
    if rem == 0:
        return [min_val] * m
    w = np.asarray(weights, dtype=np.float64)
    raw = rem * (w / w.sum())
    base = np.floor(raw).astype(int)
    leftover = int(rem - base.sum())
    if leftover > 0:
        frac = raw - base
        order = np.argsort(-frac, kind="stable")
        for idx in order[:leftover]:
            base[idx] += 1
    return [int(min_val + x) for x in base]


def power_law_schedule(
    total_u: int = 8,
    total_b: int = 8,
    stages: int = 3,
    gamma: float = 0.0,
) -> List[Tuple[int, int]]:
    if stages == 1:
        return [(total_u, total_b)]
    idx = np.arange(1, stages + 1, dtype=np.float64)
    if gamma > 0:
        w = idx ** gamma
    elif gamma < 0:
        w = (stages + 1.0 - idx) ** (-gamma)
    else:
        w = np.ones(stages, dtype=np.float64)
    us = _hamilton_apportion(total_u, w, min_val=1)
    bs = _hamilton_apportion(total_b, w, min_val=1)
    return list(zip(us, bs))


def format_schedule(sched: List[Tuple[int, int]]) -> str:
    return "->".join(f"{u}u{b}b" for u, b in sched)


SCHEDULES_8_8 = {
    "B0_8_8":   [(8, 8)],
    "B1_1x8":   [(1, 1)] * 8,
    "B2_2x4":   [(2, 2)] * 4,
    "B3_4x2":   [(4, 4)] * 2,
    "P1_1_3_4": [(1, 1), (3, 3), (4, 4)],
    "P2_1_2_5": [(1, 1), (2, 2), (5, 5)],
    "R1_4_3_1": [(4, 4), (3, 3), (1, 1)],
    "R2_5_2_1": [(5, 5), (2, 2), (1, 1)],
    "R3_6_1_1": [(6, 6), (1, 1), (1, 1)],
    "P3_1_1_6": [(1, 1), (1, 1), (6, 6)],
    "M1_2_5_1": [(2, 2), (5, 5), (1, 1)],
}
