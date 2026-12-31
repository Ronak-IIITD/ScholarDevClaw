"""Single-file SDPA operations. Only built-in fixtures are executed."""

from __future__ import annotations

import ast
import os
import stat
import tempfile
import textwrap
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import libcst as cst

from scholardevclaw.patch_generation.sdpa import _FORWARD, _VIT, preview_sdpa

_MINGPT = (
    """import math
import torch
import torch.nn as nn
import torch.nn.functional as F
class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_embd, self.n_head = config.n_embd, config.n_head
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.resid_dropout = nn.Dropout(0.)
        self.attn_dropout = nn.Dropout(config.attn_pdrop)
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                             .view(1, 1, config.block_size, config.block_size))
"""
    + textwrap.indent(ast.unparse(_FORWARD), "    ")
    + "\n"
)


def _check_template(pattern: str) -> dict[str, Any]:
    """Compare the supported forward and its actual rewrite without loading user code."""
    try:
        import torch
    except ImportError as exc:
        raise ValueError("Install PyTorch >=2.1 to verify or apply an SDPA migration") from exc

    source = {"mingpt": _MINGPT, "vit": _VIT}[pattern].encode()
    migrated = preview_sdpa(source)
    if not migrated.diff:
        raise ValueError(f"Internal {pattern} fixture did not migrate")
    config = SimpleNamespace(n_embd=32, n_head=4, block_size=32, attn_pdrop=0.2)
    models = []
    output_error = gradient_error = 0.0
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        torch.random.default_generator.manual_seed(42)
        for fixture in (source, migrated.modified):
            namespace: dict[str, Any] = {}
            # Both programs derive exclusively from package constants.
            exec(compile(fixture, "<built-in attention fixture>", "exec"), namespace)
            cls = namespace["Attention"]
            model = cls(config) if pattern == "mingpt" else cls(32, num_heads=4, attn_drop=0.2)
            models.append(model.eval())
        models[1].load_state_dict(models[0].state_dict(), strict=True)
        for length in (1, 8, 32):
            x = torch.randn(2, length, 32, requires_grad=True)
            upstream = torch.randn_like(x)
            outputs = [model(x) for model in models]
            gradients = [
                torch.autograd.grad(out, [x, *model.parameters()], upstream)
                for model, out in zip(models, outputs, strict=True)
            ]
            torch.testing.assert_close(*outputs, rtol=1e-5, atol=1e-6)
            output_error = max(output_error, (outputs[0] - outputs[1]).detach().abs().max().item())
            for a, b in zip(*gradients, strict=True):
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
                gradient_error = max(gradient_error, (a - b).abs().max().item())
    return {
        "pattern": pattern,
        "max_output_error": output_error,
        "max_gradient_error": gradient_error,
    }


def _replace(path: Path, backup: Path, original: bytes, modified: bytes) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(modified)
            stream.flush()
            os.fsync(stream.fileno())
        temp.chmod(stat.S_IMODE(path.stat().st_mode) & 0o777)
        # A hard link preserves the original inode and never overwrites an existing backup.
        os.link(path, backup, follow_symlinks=False)
        try:
            if backup.is_symlink() or backup.read_bytes() != original or not path.samefile(backup):
                raise ValueError("File changed during verification; retry")
            os.replace(temp, path)
        except BaseException:
            if temp.exists() and backup.samefile(path):
                backup.unlink()
            raise
    finally:
        temp.unlink(missing_ok=True)


def sdpa_file(root: Path, action: str, filename: str) -> dict[str, Any]:
    rel = Path(filename)
    path = root / rel
    if (
        action not in {"verify", "apply", "rollback"}
        or rel.is_absolute()
        or any(part.startswith(".") for part in rel.parts)
        or path.suffix != ".py"
        or not path.is_file()
        or path.resolve() != path
    ):
        raise ValueError("Select a regular .py file relative to the repository without symlinks")
    backup = path.with_name(path.name + ".sdpa.bak")
    if action == "rollback" and (backup.is_symlink() or not backup.is_file()):
        raise ValueError("Missing or unsafe SDPA backup")
    if action == "apply" and (backup.is_symlink() or backup.exists()):
        raise ValueError(f"Backup already exists: {backup}")
    source = (backup if action == "rollback" else path).read_bytes()
    try:
        preview = preview_sdpa(source, rel.as_posix())
        compile(preview.modified, filename, "exec")
    except (cst.ParserSyntaxError, SyntaxError, LookupError) as exc:
        raise ValueError(f"Cannot migrate {filename}: {exc}") from exc
    if not preview.diff:
        raise ValueError("No supported manual attention found in the selected file")
    checks = []
    if action == "rollback":
        if path.read_bytes() != preview.modified:
            raise ValueError("File changed since migration; refusing to discard edits")
        os.replace(backup, path)
    else:
        try:
            for pattern in sorted({s.pattern for s in preview.sites if s.pattern}):
                checks.append(_check_template(pattern))
        except (AssertionError, RuntimeError, TypeError, AttributeError) as exc:
            raise ValueError(f"SDPA template verification failed: {exc}") from exc
        if action == "apply":
            _replace(path, backup, source, preview.modified)
    return {
        "repo": str(root),
        "action": action,
        "file": filename,
        "dry_run": action == "verify",
        "verification": "template_passed" if checks else "not_run",
        "checks": checks,
        "files_scanned": 1,
        "errors": [],
        "sites": [asdict(site) for site in preview.sites],
        "diffs": {filename: preview.diff} if action != "rollback" else {},
    }
