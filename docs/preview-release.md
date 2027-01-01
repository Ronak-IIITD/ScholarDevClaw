ScholarDevClaw 2.1.0a2 previews minGPT and timm ViT attention migrations to
PyTorch SDPA. It adds single-file template verification, opt-in application
and rollback. Preview remains read-only.

With Python 3.10–3.12, activate a fresh virtual environment, download the wheel
below, then run:

```bash
python -m pip install ./scholardevclaw-2.1.0a2-py3-none-any.whl
scholardevclaw agent --repo .
nanogpt-opt --version
nanogpt-opt sdpa /path/to/minGPT
```

Type `exit` to leave the interactive agent. The separate `scholardevclaw tui`
command requires the source checkout and Bun.
The source archive can also be installed with `python -m pip install`.
`SHA256SUMS` lists checksums for both archives. Release CI installs each
archive in a fresh environment and runs the pinned minGPT demo without
PyTorch. Install PyTorch 2.1 or later in the same environment to verify or apply.

`--verify` and `--apply` compare outputs and gradients on built-in templates.
Run your own model tests before accepting a change. Keep the `.sdpa.bak` file
until you no longer need rollback.

[Usage and benchmark results](https://github.com/Ronak-IIITD/ScholarDevClaw/blob/preview-v2.1.0a2/README.md)
