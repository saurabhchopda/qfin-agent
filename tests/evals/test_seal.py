import json
import subprocess
from pathlib import Path

import pytest

from qfin_agent.evals import seal


def test_both_seals_and_clean_checkout(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        subprocess.run(["git", *args], check=True, capture_output=True)  # noqa: S607

    def commit():
        git("add", "--all")
        git("-c", "user.name=Test", "-c", "user.email=local", "commit", "-m", "checkpoint")

    git("init")
    seal.HELD.mkdir(parents=True)
    Path("src").mkdir()
    program = Path("src/measure.py")
    program.write_text("original")
    rows = "".join(json.dumps({"id": str(i)}) + "\n" for i in range(60))
    (seal.HELD / "questions.jsonl").write_text(rows)
    workspace = tmp_path / "issuer"
    (workspace / "raw").mkdir(parents=True)
    source = workspace / "raw/object"
    source.write_bytes(b"input")
    (workspace / "evidence.sqlite").write_bytes(b"data")
    Path(".gitignore").write_text("issuer/\n")
    commit()
    with pytest.raises(ValueError, match="locked"):
        seal.require_seal(workspace)
    seal.FIRST.write_text(json.dumps(seal.code_manifest()))
    commit()
    with pytest.raises(ValueError, match="required"):
        seal.evidence_manifest(workspace)
    for key in seal.KEYS[1:]:
        (seal.HELD / key).write_text(rows)
    commit()
    seal.FINAL.write_text(json.dumps(seal.evidence_manifest(workspace)))
    commit()
    seal.require_seal(workspace)
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="mismatch"):
        seal.require_seal(workspace)
    source.write_bytes(b"input")
    program.write_text("different")
    with pytest.raises(ValueError, match="clean checkout"):
        seal.require_seal(workspace)
    commit()
    with pytest.raises(ValueError, match="changed"):
        seal.require_seal(workspace)
