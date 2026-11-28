"""Benchmark warm model-pipeline inference on precomputed URL features.

The measurements exclude URL parsing, URL-feature extraction, cold model loading,
native-library allocations, and process RSS.
"""

from typing import Dict, Any
import time
import tracemalloc
import numpy as np
import pandas as pd


def benchmark_model_inference(
    model: Any,
    X_sample: pd.DataFrame,
    n_repetitions: int = 50,
) -> Dict[str, Any]:
    """Measure model-pipeline latency and Python allocations on precomputed features."""
    n_rows = len(X_sample)

    # 1. Warm-up (not timed)
    for _ in range(5):
        if hasattr(model, "predict_proba"):
            _ = model.predict_proba(X_sample)
        elif hasattr(model, "predict"):
            _ = model.predict(X_sample)

    # 2. Timing
    latencies = []
    tracemalloc.start()
    for _ in range(n_repetitions):
        t0 = time.perf_counter()
        if hasattr(model, "predict_proba"):
            _ = model.predict_proba(X_sample)
        elif hasattr(model, "predict"):
            _ = model.predict(X_sample)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)  # ms

    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    latencies = np.array(latencies)
    lat_per_url = latencies / max(1, n_rows)

    return {
        "n_samples": int(n_rows),
        "n_repetitions": int(n_repetitions),
        "mean_total_ms": float(np.mean(latencies)),
        "p50_total_ms": float(np.percentile(latencies, 50)),
        "p90_total_ms": float(np.percentile(latencies, 90)),
        "p95_total_ms": float(np.percentile(latencies, 95)),
        "p99_total_ms": float(np.percentile(latencies, 99)),
        "mean_per_url_ms": float(np.mean(lat_per_url)),
        "p50_per_url_ms": float(np.percentile(lat_per_url, 50)),
        "peak_python_traced_memory_kb": float(peak_mem / 1024.0),
        "latency_scope": "warm_model_precomputed_url_features",
        "memory_scope": "Python allocations traced by tracemalloc; excludes native allocations and process RSS",
    }
