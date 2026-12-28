import argparse
import json

from qfin_agent.cli import COMMANDS, build_parser, main
from qfin_agent.comparison.demo import scenarios


def test_subcommand_routing():
    parser = build_parser()
    registered = next(a.choices for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    assert set(registered) == set(COMMANDS)


def test_cli_roundtrip(tmp_path, capsys):
    where = ["--workspace", str(tmp_path), "--json"]
    for i, req in enumerate(scenarios()):
        assert main(["compare", req.question, "--as-of", req.as_of.isoformat(), *where]) == 0
        record = json.loads(capsys.readouterr().out)
        assert record["status"] == ("answered" if i < 4 else "abstain")
        assert record["conclusion"]["kind"] == ["leader", "split", "descriptive", "leader", "insufficient"][i]
        key = record["comparison_id"]
        assert main(["show", key, *where]) == 0
        assert json.loads(capsys.readouterr().out) == record
    assert main(["verify", key, *where[:-1]]) == 0
    assert "identical" in capsys.readouterr().out
    assert (
        main(
            [
                "compare",
                "--metric",
                "operating_margin",
                "--issuer",
                "META",
                "--issuer",
                "MSFT",
                "--as-of",
                "2026-12-27",
                *where,
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["status"] == "answered"
    assert main(["issuers", *where]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 8
    assert main(["coverage", "COST", *where]) == 0
    assert len(json.loads(capsys.readouterr().out)["cells"]) == 14
    assert main(["ingest", "--from-raw", "--cik", "17", *where]) == 2
