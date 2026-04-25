"""Metric functions and shared utilities for hwrs640-minLSTM."""

from __future__ import annotations

import functools
import time
from typing import Any, Callable

import numpy as np
import torch

_KGE_MEAN_FLOW_BENCH: float = 1.0 - np.sqrt(2.0)


def get_device() -> torch.device:
    """Return the best available torch device (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def timed(fn: Callable) -> Callable:
    """
    Decorator that transparently times a function call.

    The wrapped function returns a ``(result, elapsed_seconds)`` tuple
    instead of just ``result``, leaving the original callable unmodified
    so it can still be used un-decorated in tests.

    Example
    -------
    >>> loss, dt = timed(train_one_epoch)(model, loader, ...)
    >>> print(f"epoch took {dt:.2f}s")
    """
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> tuple[Any, float]:
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        return result, time.perf_counter() - t0
    return wrapper


def _pearson_r(obs: np.ndarray, sim: np.ndarray) -> float:
    """
    Pearson correlation coefficient; NaN when either series is constant.

    Args:
        obs: Observed values.
        sim: Simulated values.

    Returns:
        Pearson correlation coefficient.
    """
    if obs.std() < 1e-10 or sim.std() < 1e-10:
        return float("nan")
    return float(np.corrcoef(obs, sim)[0, 1])


def nse(obs: np.ndarray, sim: np.ndarray) -> float:
    """
    Nash-Sutcliffe Efficiency.

    Args:
        obs: Observed values.
        sim: Simulated values.

    Returns:
        Nash-Sutcliffe Efficiency.
    """
    denom = np.sum((obs - obs.mean()) ** 2)
    if denom < 1e-10:
        return float("nan")
    return float(1.0 - np.sum((obs - sim) ** 2) / denom)


def log_nse(obs: np.ndarray, sim: np.ndarray, eps: float = 1e-6) -> float:
    """
    NSE computed on log-transformed flows.

    Args:
        obs: Observed values.
        sim: Simulated values.
        eps: Small offset added before log to avoid log(0).

    Returns:
        NSE computed on log-transformed flows.
    """
    return nse(np.log(obs + eps), np.log(sim + eps))


def kge(obs: np.ndarray, sim: np.ndarray) -> float:
    """
    Kling-Gupta Efficiency.

    Args:
        obs: Observed values.
        sim: Simulated values.

    Returns:
        Kling-Gupta Efficiency.
    """
    r = _pearson_r(obs, sim)
    if np.isnan(r):
        return float("nan")
    alpha = sim.std() / (obs.std() + 1e-10)
    beta  = sim.mean() / (obs.mean() + 1e-10)
    return float(1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))


def kge_ss(obs: np.ndarray, sim: np.ndarray,
           benchmark: float = _KGE_MEAN_FLOW_BENCH) -> float:
    """
    KGE Skill Score.

    Args:
        obs: Observed values.
        sim: Simulated values.
        benchmark: Benchmark value.

    Returns:
        KGE Skill Score.
    """
    k = kge(obs, sim)
    if np.isnan(k):
        return float("nan")
    return float((k - benchmark) / (1.0 - benchmark))


def pbias(obs: np.ndarray, sim: np.ndarray) -> float:
    """
    Percent Bias.

    Args:
        obs: Observed values.
        sim: Simulated values.

    Returns:
        Percent Bias.
    """
    total_obs = np.sum(obs)
    if abs(total_obs) < 1e-10:
        return float("nan")
    return float(100.0 * np.sum(sim - obs) / total_obs)


def rmse(obs: np.ndarray, sim: np.ndarray) -> float:
    """
    Root Mean Square Error.

    Args:
        obs: Observed values.
        sim: Simulated values.

    Returns:
        Root Mean Square Error.
    """
    return float(np.sqrt(np.mean((obs - sim) ** 2)))


def mae(obs: np.ndarray, sim: np.ndarray) -> float:
    """
    Mean Absolute Error.

    Args:
        obs: Observed values.
        sim: Simulated values.

    Returns:
        Mean Absolute Error.
    """
    return float(np.mean(np.abs(obs - sim)))


def pearson_r(obs: np.ndarray, sim: np.ndarray) -> float:
    """Pearson correlation coefficient between obs and sim.

    Args:
        obs: Observed values.
        sim: Simulated values.

    Returns:
        Pearson correlation coefficient.
    """
    return _pearson_r(obs, sim)


def compute_all(obs: np.ndarray, sim: np.ndarray) -> dict[str, float]:
    """
    Compute the full suite of metrics and return as a dict.

    Keys
    ----
    nse, log_nse, kge, kge_ss, pbias, rmse, mae, pearson_r
    """
    return {
        "nse":       nse(obs, sim),
        "log_nse":   log_nse(obs, sim),
        "kge":       kge(obs, sim),
        "kge_ss":    kge_ss(obs, sim),
        "pbias":     pbias(obs, sim),
        "rmse":      rmse(obs, sim),
        "mae":       mae(obs, sim),
        "pearson_r": pearson_r(obs, sim),
    }
