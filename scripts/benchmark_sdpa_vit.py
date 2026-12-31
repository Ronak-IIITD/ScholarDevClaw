"""Run the full pinned timm ViT-B/16 before and after the CLI migration."""

import importlib
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional

REVISION = "2696eedd1b1763b9da06e68c1af3c5ed360fe687"
TARGET = "timm/models/vision_transformer.py"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def migrate(root, action):
    result = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "scholardevclaw.nano_cli",
            "sdpa",
            str(root),
            action,
            TARGET,
            "--json",
        ],
        text=True,
    )
    return json.loads(result)


def measure(models):
    images = torch.randn(2, 3, 384, 384, device=DEVICE, requires_grad=True)
    labels = torch.tensor([15, 72], device=DEVICE)
    timings = [[], []]
    with torch.inference_mode():
        with patch.object(
            functional,
            "scaled_dot_product_attention",
            wraps=functional.scaled_dot_product_attention,
        ) as spy:
            baseline = models[0](images)
            assert spy.call_count == 0
            migrated = models[1](images)
            assert spy.call_count == 12
        torch.testing.assert_close(baseline, migrated, atol=1e-4, rtol=1e-4)
        for i in range(35):
            for j in (i % 2, 1 - i % 2):
                if DEVICE == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                models[j](images)
                if DEVICE == "cuda":
                    torch.cuda.synchronize()
                if i >= 5:
                    timings[j].append((time.perf_counter() - start) * 1000)

    optimizers = [torch.optim.SGD(model.parameters(), lr=1e-4) for model in models]
    losses = []
    max_gradient_error = 0.0
    for _ in range(3):
        gradients = []
        pair = []
        for model, optimizer in zip(models, optimizers, strict=True):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            images.grad = None
            loss = functional.cross_entropy(model(images), labels)
            loss.backward()
            gradients.append([images.grad, *(p.grad for p in model.parameters())])
            pair.append(loss.detach())
            optimizer.step()
        torch.testing.assert_close(*pair, atol=1e-4, rtol=1e-4)
        losses.append([v.item() for v in pair])
        for a, b in zip(*gradients, strict=True):
            assert a is not None and b is not None
            torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
            max_gradient_error = max(max_gradient_error, (a - b).abs().max().item())
    return {
        "timm_revision": REVISION,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name() if DEVICE == "cuda" else DEVICE,
        "parameters": sum(p.numel() for p in models[0].parameters()),
        "median_forward_ms": list(map(statistics.median, timings)),
        "max_logit_error": (baseline - migrated).abs().max().item(),
        "max_gradient_error": max_gradient_error,
        "training_losses": losses,
    }


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        subprocess.run(
            [
                "git",
                "fetch",
                "-q",
                "--depth=1",
                "https://github.com/huggingface/pytorch-image-models.git",
                REVISION,
            ],
            cwd=root,
            check=True,
            timeout=120,
        )
        subprocess.run(
            ["git", "checkout", "-q", "--detach", REVISION], cwd=root, check=True
        )
        sys.path.insert(0, tmp)
        from timm.models import vision_transformer as vit

        assert Path(vit.__file__).resolve() == root / TARGET
        source = (root / TARGET).read_bytes()
        original = vit.vit_base_patch16_384(pretrained=False).eval().to(DEVICE)
        migrate(root, "--apply")
        try:
            importlib.reload(vit)
            migrated = vit.vit_base_patch16_384(pretrained=False).eval().to(DEVICE)
            migrated.load_state_dict(original.state_dict(), strict=True)
            report = measure([original, migrated])
        finally:
            migrate(root, "--rollback")
            assert (root / TARGET).read_bytes() == source
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
