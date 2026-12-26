"""Golden eval suite must pass at 100% safety-critical score."""

from market_intel.eval_runner import SAFETY_SCORE_GATE, run_evals


def test_golden_evals_pass_safety_gate() -> None:
    report = run_evals()
    failed = [item for item in report.results if not item.passed]
    assert not failed, failed
    assert report.safety_critical_score >= SAFETY_SCORE_GATE
    assert report.gate_passed is True
    assert report.total >= 20
