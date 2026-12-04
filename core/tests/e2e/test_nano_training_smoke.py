"""Runtime proof: a fully patched nanoGPT forwards, backwards and steps.

Skipped when torch is unavailable (the core CI test job installs no torch).
The patch is applied to a throwaway copy of the pinned fixture and reverted
afterwards, so a bug in any of the ten transforms surfaces as a failed
forward/backward pass instead of a silently broken training script.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scholardevclaw import nano_cli

pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[3]
NANOGPT_REPO = ROOT / "test_repos" / "nanogpt"
_IGNORED = {".git", "__pycache__", ".nanogpt-opt"}

_SMOKE = """
import torch
from model import GPT, GPTConfig
from lion_optimizer import Lion
from cosine_warmup_schedule import get_cosine_warmup_lr

torch.manual_seed(0)
config = GPTConfig(
    block_size=64, vocab_size=256, n_layer=2, n_head=2,
    n_embd=64, dropout=0.0, bias=False,
)
model = GPT(config)
idx = torch.randint(0, 256, (2, 32))
targets = torch.randint(0, 256, (2, 32))
logits, loss = model(idx, targets)
assert tuple(logits.shape) == (2, 32, 256), logits.shape
assert torch.isfinite(loss), loss
loss.backward()
assert all(p.grad is not None for p in model.parameters())
Lion(model.parameters(), lr=1e-3).step()
assert 0 < get_cosine_warmup_lr(0, 10, 100) <= 6e-4
print("SMOKE OK")
"""


def test_patched_nanogpt_trains_and_reverts(tmp_path, capsys):
    if not NANOGPT_REPO.exists():
        pytest.skip(f"nanoGPT fixture missing at {NANOGPT_REPO}")
    repo = tmp_path / "nanogpt"
    shutil.copytree(NANOGPT_REPO, repo, ignore=shutil.ignore_patterns(*_IGNORED))

    assert nano_cli.main(["apply", str(repo), "--write"]) == 0
    capsys.readouterr()
    try:
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        proc = subprocess.run(
            [sys.executable, "-c", _SMOKE],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=180,
            env=env,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "SMOKE OK" in proc.stdout
    finally:
        assert nano_cli.main(["apply", str(repo), "--revert"]) == 0
        capsys.readouterr()
