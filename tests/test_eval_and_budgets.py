"""Tests for the CI evaluation harness, Success Criteria gates, and license audit."""

from pathlib import Path

from hmv.eval import (
    audit_licenses,
    evaluate_cross_lingual_similarity_delta,
    evaluate_live_v2v_gate,
    run_ci_benchmark,
)


def test_ci_benchmark_and_license_audit() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    assert audit_licenses(repo_root) == []

    summary = run_ci_benchmark()
    assert summary.stage1_self_contained_bytes <= 8_100_000
    assert summary.tts_plus_cloner_bytes <= 9_200_000
    assert summary.tts_plus_v2v_bytes <= 9_900_000
    assert summary.full_bundle_bytes <= 11_000_000
    assert summary.ttfa_ms <= 25.0
    assert summary.cpu_rtf <= 0.03
    assert summary.vdna_compile_ms < 15.0
    assert summary.v2v_frame_ms <= 25.0
    assert summary.barge_in_span_exact
    assert summary.watermark_24k_ok and summary.watermark_8k_mulaw_ok


def test_success_criteria_gate_evaluators() -> None:
    assert evaluate_cross_lingual_similarity_delta(
        cloned_cosine=0.71, human_bilingual_cosine=0.75, hinglish_wer=0.045
    )
    assert not evaluate_cross_lingual_similarity_delta(
        cloned_cosine=0.60, human_bilingual_cosine=0.75, hinglish_wer=0.045
    )
    assert evaluate_live_v2v_gate(noisy_hinglish_wer=0.065, dnsmos_score=3.95, target_cosine_delta=0.06)
    assert not evaluate_live_v2v_gate(noisy_hinglish_wer=0.11, dnsmos_score=3.95, target_cosine_delta=0.06)


def test_benchmark_cli_entrypoint() -> None:
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, "-m", "hmv.eval.benchmark", "--ci", "--check-licenses"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "License audit passed" in proc.stdout
    assert "stage1_self_contained_bytes" in proc.stdout

