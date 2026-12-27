"""Two-stage held-out guard. No issuer evidence is opened during the first seal."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

BASE = Path("evals/v04")
HELD = BASE / "heldout"
FIRST = HELD / "code.json"
FINAL = HELD / "manifest.json"
EXECUTABLE = ("src", "scripts", "pyproject.toml", "uv.lock", str(BASE / "PROTOCOL.md"), str(HELD / "questions.jsonl"))
KEYS = ("questions.jsonl", "labels.jsonl", "commentary_questions.jsonl", "commentary_labels.jsonl")


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()  # noqa: S603,S607


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def clean() -> None:
    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("A clean checkout is required for a held-out run.")


def code_manifest() -> dict[str, Any]:
    names = git("ls-files", "--", *EXECUTABLE).splitlines()
    if not names or not (HELD / "questions.jsonl").is_file():
        raise ValueError("Run from the project root with committed questions.")
    return {"code_revision": git("rev-parse", "HEAD"), "sha256": {n: checksum(Path(n)) for n in names}}


def check_code() -> None:
    clean()
    if not FIRST.is_file():
        raise ValueError("Held-out code has not been sealed.")
    original = json.loads(FIRST.read_bytes())
    if original.get("sha256") != code_manifest()["sha256"]:
        raise ValueError("Executable inputs or questions changed after the first seal.")
    revision = original["code_revision"]
    if not isinstance(revision, str) or len(revision) != 40 or any(c not in "abcdef0123456789" for c in revision):
        raise ValueError("Invalid sealed code revision.")
    if git("diff", "--name-only", revision, "HEAD", "--", *EXECUTABLE):
        raise ValueError("The checkout differs from the sealed revision.")


def evidence_manifest(workspace: Path, *, validate_ids: bool = True) -> dict[str, Any]:
    check_code()
    paths = [HELD / k for k in KEYS]
    if not all(p.is_file() for p in paths):
        raise ValueError("Both held-out question sets and keys are required.")
    pairs = [(paths[0], paths[1], 60), (paths[2], paths[3], 60)]
    for questions, answers, n in pairs if validate_ids else []:
        prompts = [json.loads(line)["id"] for line in questions.read_text().splitlines()]
        keys = [json.loads(line)["id"] for line in answers.read_text().splitlines()]
        if len(prompts) < n or len(set(prompts)) != len(prompts) or sorted(prompts) != sorted(keys):
            raise ValueError("Incomplete or duplicated held-out case IDs.")
    db = workspace / "evidence.sqlite"
    override = workspace / "concepts.local.json"
    inputs = sorted(p for p in (workspace / "raw").rglob("*") if p.is_file())
    if not db.is_file() or not inputs:
        raise ValueError("Missing sealed issuer inputs.")
    return {
        "code_revision": json.loads(FIRST.read_bytes())["code_revision"],
        "first_sha256": checksum(FIRST),
        "sha256": {p.name: checksum(p) for p in paths},
        "database": checksum(db),
        "legacy": checksum(HELD / "s1.jsonl.gz") if (HELD / "s1.jsonl.gz").is_file() else None,
        "concepts_local": checksum(override) if override.exists() else None,
        "raw": {str(p.relative_to(workspace)): checksum(p) for p in inputs},
    }


def require_seal(workspace: Path) -> None:
    clean()
    if not FINAL.is_file():
        raise ValueError("Held-out evaluation is locked until both seals are committed.")
    if json.loads(FINAL.read_bytes()) != evidence_manifest(workspace, validate_ids=False):
        raise ValueError("Held-out manifest mismatch.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("code", "inputs", "check"))
    parser.add_argument("--workspace", type=Path)
    args = parser.parse_args()
    clean()
    if args.stage != "code" and not args.workspace:
        parser.error("Specify --workspace for the input seal or verification.")
    if args.stage == "check":
        require_seal(args.workspace)
        return
    path, manifest = (FIRST, code_manifest()) if args.stage == "code" else (FINAL, evidence_manifest(args.workspace))
    with path.open("x") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
