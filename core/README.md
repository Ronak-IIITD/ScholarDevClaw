# ScholarDevClaw

`nanogpt-opt sdpa` previews supported minGPT and timm ViT migrations to PyTorch
SDPA. Install the `torch` extra for `--verify FILE` and `--apply FILE`.
Checks run on built-in templates only. `--rollback FILE` restores an unchanged
migration from its sibling backup.

Static preview runs on Python 3.10–3.12 without PyTorch or API
credentials. Use PyTorch 2.1 or later for migrations. The command reports
`verification: "not_run"` for its static preview.

- [Installation and migration instructions](https://github.com/Ronak-IIITD/ScholarDevClaw#verify-apply-and-undo-one-file)
- [Reproduce the pinned minGPT demo](https://github.com/Ronak-IIITD/ScholarDevClaw#reproduce-the-demo)
- [Contribute an attention fixture](https://github.com/Ronak-IIITD/ScholarDevClaw/blob/main/CONTRIBUTING.md)

The distribution includes the existing `scholardevclaw` CLI. See the
[CLI guide](https://github.com/Ronak-IIITD/ScholarDevClaw/blob/main/GUIDE.md) for
that interface.
