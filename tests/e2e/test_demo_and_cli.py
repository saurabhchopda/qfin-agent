"""The documented commands, run the way a reader runs them."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from qfin_agent.cli import main


def test_demo_summary_and_rerun(tmp_path: Path, capsys) -> None:
    assert main(["demo", "--workspace", str(tmp_path)]) == 0
    first = capsys.readouterr().out
    for expected in (
        "improved +29.98 bps",
        "declined -135.48 bps",
        "identical record recovered",
        "block by POSITION_CAP",
    ):
        assert expected in first
    records = {p: p.read_bytes() for p in tmp_path.glob("runs/*/record.json")}
    assert main(["demo", "--workspace", str(tmp_path)]) == 0
    assert capsys.readouterr().out == first
    assert {p: p.read_bytes() for p in tmp_path.glob("runs/*/record.json")} == records


NO_NETWORK = """
import sys
def refuse(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        raise RuntimeError("network use: " + event)
sys.addaudithook(refuse)
"""


def test_demo_uses_no_network_and_no_environment(tmp_path: Path) -> None:
    """CI also runs the demo in a container with no network interface."""
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    probe = NO_NETWORK + "import socket; socket.create_connection(('127.0.0.1', 9))"
    blocked = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=env)
    assert "network use" in blocked.stderr
    code = NO_NETWORK + "from qfin_agent.cli import main; sys.exit(main(sys.argv[1:]))"
    command = [sys.executable, "-c", code, "demo", "--workspace", str(tmp_path / "out")]
    done = subprocess.run(command, capture_output=True, text=True, env=env, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert "improved +29.98 bps" in done.stdout


def test_ask_scenario_and_show_share_one_record(tmp_path: Path, capsys) -> None:
    portfolio = tmp_path / "portfolio.json"
    portfolio.write_text(
        json.dumps(
            {
                "cash_weight": 0.35,
                "current_drawdown": 0,
                "positions": [{"ticker": "AAPL", "weight": 0.05}, {"ticker": "OTHER", "weight": 0.6}],
            }
        )
    )
    where = ["--workspace", str(tmp_path), "--json"]
    question = ["ask", "Did Apple's operating margin improve in the quarter?", "--as-of", "2023-08-04T10:00:00-04:00"]
    assert main([*question, "--portfolio", str(portfolio), "--propose-weight", "0.2", *where]) == 0
    fresh = json.loads(capsys.readouterr().out)
    assert (fresh["source"], fresh["record"]["policy"]["decision"]) == ("fresh_run", "block")
    run_id = fresh["record"]["run_id"]
    assert main(["scenario", run_id, "--max-position-weight", "0.25", *where]) == 0
    assert json.loads(capsys.readouterr().out)["record"]["parent_run_id"] == run_id
    assert main(["show", run_id, *where]) == 0
    stored = json.loads(capsys.readouterr().out)
    assert stored == {"source": "stored_output", "record": fresh["record"]}
    assert main(["view", "--workspace", str(tmp_path)]) == 0


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["show", "run-0000000000000000"], "no stored run"),
        (["ask", "Did Apple's operating margin improve?", "--as-of", "2023-08-04T10:00:00"], "timezone"),
        (["ask", "Did Apple's operating margin improve?", "--propose-weight", "nan"], "finite"),
    ],
)
def test_errors_are_short_and_exit_nonzero(tmp_path: Path, capsys, arguments: list[str], message: str) -> None:
    assert main([*arguments, "--workspace", str(tmp_path)]) == 2
    error = capsys.readouterr().err
    assert message in error
    assert "Traceback" not in error


def test_old_command_form_still_parses() -> None:
    from qfin_agent.cli import build_parser

    args = build_parser().parse_args(
        ["research", "aapl", "--walk-forward", "--train-bars", "126", "--position-size", "0.1"]
    )
    assert (args.ticker, args.rolling, args.warmup_bars, args.target_weight) == ("AAPL", True, 126, 0.1)
