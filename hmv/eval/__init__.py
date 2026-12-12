"""Evaluation and CI benchmark utilities."""

__all__ = [
    "BenchmarkSummary",
    "audit_licenses",
    "evaluate_cross_lingual_similarity_delta",
    "evaluate_live_v2v_gate",
    "run_ci_benchmark",
]


def __getattr__(name: str):
    if name in __all__:
        from hmv.eval import benchmark as _bench
        return getattr(_bench, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

