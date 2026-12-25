"""CLI demo covers the three Module 1 scenarios."""

from market_intel.cli import main, run_demo


def test_demo_exits_zero_and_prints_three_scenarios(capsys) -> None:
    assert run_demo() == 0
    output = capsys.readouterr().out
    assert "PAPER/PRACTICE ONLY" in output
    assert "Normal trade check" in output
    assert "HIGH-impact CPI blackout" in output
    assert "weekly drawdown halt" in output
    assert "units=500" in output
    assert "allowed=True" in output
    assert "allowed=False" in output
    assert "Demo complete." in output


def test_cli_demo_command(capsys) -> None:
    assert main(["demo"]) == 0
    assert "Demo complete." in capsys.readouterr().out


def test_cli_without_command_prints_help(capsys) -> None:
    assert main([]) == 1
    captured = capsys.readouterr()
    assert "demo" in captured.out.lower() or "demo" in captured.err.lower()
