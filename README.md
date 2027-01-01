# ScholarDevClaw

Migrate supported minGPT and timm Vision Transformer attention to PyTorch's
`scaled_dot_product_attention` (SDPA). `nanogpt-opt sdpa` previews the diff and
explains skipped patterns. Writes require an explicit file and `--apply`.

## Install the local agent

Linux, macOS or WSL with Bash, curl and Python 3.10–3.12 including `venv`:

```bash
curl -fsSL https://ronak-iiitd.github.io/ScholarDevClaw/install.sh | bash
```

[Inspect the installer](landing/install.sh) before running it. It verifies the
preview wheel's SHA-256, installs in `~/.local/share/scholardevclaw` and links
both commands into `~/.local/bin`. No sudo or shell profile changes. If needed,
run `export PATH="$HOME/.local/bin:$PATH"`.

From a trusted project directory:

```bash
scholardevclaw agent --repo .
```

Type `help` for commands or `exit` to quit. The agent can run shell commands
and edit files. For a read-only SDPA preview, run `nanogpt-opt sdpa .` directly.
The separate `scholardevclaw tui` requires the source checkout and Bun.

PyTorch is optional. To enable `--verify` and `--apply`, install a compatible
PyTorch build in the agent environment, for example:

```bash
"$HOME/.local/share/scholardevclaw/current/bin/python" -m pip install 'torch>=2.1'
```

## Benchmark results: timm ViT-Base/16

Migrating one attention class in [timm v0.6.13](https://github.com/huggingface/pytorch-image-models/blob/2696eedd1b1763b9da06e68c1af3c5ed360fe687/timm/models/vision_transformer.py#L202-L227)
enabled SDPA in all 12 blocks of an 86.9-million-parameter Vision Transformer.
**Median inference latency for the full model fell by about 10%** in two GPU runs.

| Run | Original | With SDPA | Latency reduction |
|---|---:|---:|---:|
| 1 | 60.32 ms | 54.41 ms | 9.8% |
| 2 | 61.39 ms | 55.01 ms | 10.4% |

Both runs used an RTX 4050 Laptop GPU, PyTorch 2.12.0+cu130 and FP32 batches
of two synthetic 384 × 384 images. Each median covers 30 timed forward passes
per model after five warmups, alternating which model ran first.

| Check | Result |
|---|---|
| Inference logits | Maximum absolute difference: 2.69 × 10⁻⁶ or less |
| Three SGD steps | Losses matched within tolerance; maximum absolute input and parameter gradient difference below 4.19 × 10⁻⁶ |
| Rollback | Restored the original source file byte for byte |

The [benchmark](scripts/benchmark_sdpa_vit.py) used identical randomly initialized
weights. It measured numerical agreement and latency on this device. Accuracy
on real images and performance on other hardware remain untested.

## Alternative: install from source

Use Python 3.10–3.12 and Git. From this checkout, install the current CLI
with PyTorch for numerical checks. For static preview alone use `./core`
without the `[torch]` extra.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install './core[torch]'
nanogpt-opt --version
```

The [2.1.0a2 prerelease](https://github.com/Ronak-IIITD/ScholarDevClaw/releases/tag/preview-v2.1.0a2)
includes the wheel, source archive and checksums.

## Reproduce the demo

```bash
python scripts/demo_sdpa.py
```

The script fetches minGPT at
[`37baab71b9ab`](https://github.com/karpathy/minGPT/blob/37baab71b9abea1b76ab957409a1cc2fbfba8a26/mingpt/model.py)
into a temporary directory. It shows the proposed diff, checks that the checkout
stayed clean, and shows what happens when a copy uses custom attention scaling.
![Terminal demo showing the minGPT diff and custom-scale refusal](docs/sdpa-preview.gif)

To try a checkout of your own:

```bash
nanogpt-opt sdpa /path/to/repo
nanogpt-opt sdpa /path/to/repo --json
```

## Supported patterns

| Attention pattern | Preview result |
|---|---|
| Pinned minGPT's manual causal attention | Proposes an SDPA call using the existing mask and attention dropout mode |
| timm v0.6.13 `vision_transformer.Attention` | Preserves explicit scale, dropout mode and output layout |
| Already calls native SDPA, as in nanoGPT | Reports `already_migrated` and emits no diff for the site |
| Custom scaling, masks, or ambiguous bindings | Reports `unsupported` with a reason and emits no diff for the site |

## Verify, apply and undo one file

Use a trusted, idle checkout with no concurrent writers. Review the diff first.
Paths following flags are relative to the repository root.

```bash
nanogpt-opt sdpa /path/to/minGPT --verify mingpt/model.py --json
nanogpt-opt sdpa /path/to/minGPT --apply mingpt/model.py
# Run your own model tests. To undo the migration:
nanogpt-opt sdpa /path/to/minGPT --rollback mingpt/model.py
```

Preview reports `not_run`. Verify and apply compare outputs, input gradients
and parameter gradients on built-in CPU fixtures in eval mode (lengths 1, 8,
32; `rtol=1e-5`, `atol=1e-6`). `template_passed` covers the matched pattern.
The CLI never imports the target model. Check custom hooks, training, target
PyTorch compatibility and deployment hardware separately.

Apply rewrites all supported sites in the selected file, creates a sibling
`.sdpa.bak` hard link to the original, and atomically replaces the file.
Existing backups block application. Rollback requires the current bytes to
match the migration regenerated from the backup. Use the same CLI version.
Keep the backup private and remove it after accepting the change.

## Contributing

Start with the [contributor guide](CONTRIBUTING.md) or
[submit an attention pattern](https://github.com/Ronak-IIITD/ScholarDevClaw/issues/new?template=attention_pattern.md)
with a small source fixture and the expected result.

The existing `analyze`, `suggest`, `apply`, and `validate` commands cover the
earlier transformer patch workflow. See the [nanoGPT demo recording](demo-nanogpt.mp4)
and the [legacy CLI guide](GUIDE.md) for those workflows and the wider project.

[MIT License](LICENSE)
