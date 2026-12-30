"""CLI demo covers Module 2 journal, metrics, and eval commands."""

from market_intel.cli import main, run_demo


def test_demo_exits_zero_and_prints_module_2_scenarios(capsys) -> None:
    assert run_demo(journal_file=":memory:") == 0
    output = capsys.readouterr().out
    assert "PAPER/PRACTICE ONLY" in output
    assert "Normal trade check" in output
    assert "HIGH-impact CPI blackout" in output
    assert "weekly drawdown halt" in output
    assert "Calendar outage fail-closed" in output
    assert "units=500" in output
    assert "allowed=True" in output
    assert "allowed=False" in output
    assert "duplicate_skipped=True" in output
    assert "Journal expectancy metrics" in output
    assert "Demo complete." in output


def test_cli_demo_command(capsys, tmp_path) -> None:
    journal = tmp_path / "demo.db"
    assert main(["demo", "--journal", str(journal)]) == 0
    captured = capsys.readouterr().out
    assert "Demo complete." in captured
    assert journal.exists()
    assert main(["metrics", "--journal", str(journal)]) == 0
    metrics_out = capsys.readouterr().out
    assert "Expectancy (R)" in metrics_out
    assert "Weekly 5% breaker" in metrics_out


def test_cli_eval_command(capsys) -> None:
    assert main(["eval"]) == 0
    output = capsys.readouterr().out
    assert "Safety-critical" in output
    assert "PASS" in output


def test_cli_without_command_prints_help(capsys) -> None:
    assert main([]) == 1
    captured = capsys.readouterr()
    text = (captured.out + captured.err).lower()
    assert "demo" in text
    assert "metrics" in text
    assert "eval" in text
    assert "intel" in text
    assert "traces" in text
    assert "webhook" in text
    assert "oanda-probe" in text
    assert "autotrade" in text
    assert "autotrade-status" in text
    assert "ml-backfill" in text
    assert "ml-status" in text
    assert "shadow-status" in text
    assert "leverage-report" in text


def test_cli_intel_traces_and_webhook(capsys, tmp_path) -> None:
    journal = tmp_path / "intel.db"
    assert main(["intel", "--journal", str(journal)]) == 0
    intel_out = capsys.readouterr().out
    assert "PAPER/PRACTICE ONLY" in intel_out
    assert "Intel run complete." in intel_out
    assert "Prompt hash" in intel_out
    assert main(["traces", "--journal", str(journal)]) == 0
    traces_out = capsys.readouterr().out
    assert "Market-intel traces" in traces_out
    assert "Total estimated cost USD" in traces_out
    assert main(["webhook", "--journal", str(journal)]) == 0
    webhook_out = capsys.readouterr().out
    assert "TradingView paper webhook" in webhook_out
    assert "Accepted     : True" in webhook_out
