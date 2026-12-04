"""End-to-end proof: all frozen specs apply to nanoGPT and revert byte-identically.

Runs against the pinned ``test_repos/nanogpt`` checkout that CI clones. The
test copies the fixture, applies every supported spec, checks the generated
code parses and the creation-only specs left the training script intact, then
proves a second run is a no-op and ``--revert`` restores the exact bytes.
"""

from __future__ import annotations

import ast
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from scholardevclaw import nano_cli
from scholardevclaw.nano_specs import list_supported_specs

ROOT = Path(__file__).resolve().parents[3]
NANOGPT_REPO = ROOT / "test_repos" / "nanogpt"
_IGNORED = {".git", "__pycache__", ".nanogpt-opt"}


def _fixture() -> Path:
    if not NANOGPT_REPO.exists():
        pytest.skip(
            f"nanoGPT not found at {NANOGPT_REPO}. "
            "Run: git clone https://github.com/karpathy/nanoGPT.git test_repos/nanogpt"
        )
    return NANOGPT_REPO


def _snapshot(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and not _IGNORED.intersection(path.relative_to(root).parts)
    }


def test_all_specs_roundtrip_byte_identically(tmp_path, capsys):
    repo = tmp_path / "nanogpt"
    shutil.copytree(_fixture(), repo, ignore=shutil.ignore_patterns(*_IGNORED))
    before = _snapshot(repo)
    specs = list_supported_specs()
    assert len(specs) == 10

    assert nano_cli.main(["apply", str(repo), "--write", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert {entry["spec"] for entry in payload["results"]} == set(specs)
    assert all(entry["ok"] for entry in payload["results"])

    lion = repo / "lion_optimizer.py"
    schedule = repo / "cosine_warmup_schedule.py"
    assert "def step" in lion.read_text()
    assert "get_cosine_warmup_lr" in schedule.read_text()
    # The corruption regression: renames must not break the training script.
    assert "def configure_optimizers" in (repo / "model.py").read_text()
    assert "def get_lr" in (repo / "train.py").read_text()

    for path in sorted(repo.rglob("*.py")):
        ast.parse(path.read_text(), filename=str(path))

    assert nano_cli.main(["apply", str(repo), "--write"]) == 0
    assert "nothing to apply" in capsys.readouterr().out

    assert nano_cli.main(["apply", str(repo), "--revert"]) == 0
    capsys.readouterr()
    assert _snapshot(repo) == before, "revert must restore byte-identical files"
    assert not (repo / ".nanogpt-opt").exists()
    assert not lion.exists() and not schedule.exists()
