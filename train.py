"""Supervised fine-tuning of the pretrained Ming RGBA decoder output projection."""
import json
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from layers import tensor

BASE = "inclusionAI/Ming-Image-0.2-Design-Layer"
STEPS = 240
VALIDATION = range(100_000, 100_016)
TEST = range(200_000, 200_032)


def errors(pred, target):
    color, alpha = pred.split([3, 1], dim=1)
    rgb, matte = target.split([3, 1], dim=1)
    difference = (alpha - matte).abs()
    band = F.max_pool2d(matte, 5, 1, 2) + F.max_pool2d(-matte, 5, 1, 2)
    # Compositing over black and white scores visible color and transparency together.
    black = color * alpha - rgb * matte
    white = black + matte - alpha
    return {
        "alpha_mae": difference.mean(),
        "edge_mae": (band * difference).sum() / band.sum().clamp_min(1),
        "composite_mae": (black.abs().mean() + white.abs().mean()) / 2,
    }


def score(values):
    return values["alpha_mae"] + values["edge_mae"] + values["composite_mae"]


def reconstruct(vae, target, temporal):
    x = target.mul(2).sub(1)
    if temporal:
        x = x.unsqueeze(2)
    with torch.no_grad():
        latent = vae.encode(x).latent_dist.mode()
    out = vae.decode(latent).sample
    if temporal:
        out = out.squeeze(2)
    if out.shape != target.shape:
        raise ValueError(f"Unexpected RGBA output {out.shape}, target {target.shape}")
    return ((out.float() + 1) / 2).clamp(0, 1)


@torch.no_grad()
def evaluate(vae, temporal, seeds, device):
    rows = []
    for seed in seeds:
        target = tensor(seed, 256).to(device)
        rows.append(errors(reconstruct(vae, target, temporal), target))
    return {name: torch.stack([row[name] for row in rows]).mean().item() for name in rows[0]}


def train(run, upstream, commit):
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    run = Path(run)
    meta_file = run / "run.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text())
        if meta["code_revision"] != subprocess.check_output(["git", "-C", upstream, "rev-parse", "HEAD"], text=True).strip():
            raise RuntimeError("Resume requires the original Ming code revision")
    else:
        from huggingface_hub import model_info
        meta = dict(name="Layars-1", base=BASE, revision=model_info(BASE).sha,
                    code_revision=subprocess.check_output(["git", "-C", upstream, "rev-parse", "HEAD"], text=True).strip(),
                    steps=STEPS, objective="Synthetic RGBA decoder reconstruction")
        meta_file.write_text(json.dumps(meta, indent=2))
        commit()
    snapshot = Path(snapshot_download(BASE, revision=meta["revision"], allow_patterns=["vae/*"]))
    config = json.loads((snapshot / "vae/config.json").read_text())
    temporal = config["_class_name"] == "AutoencoderKLQwenImage"
    if temporal:
        sys.path.insert(0, str(upstream))
        from diffusion.autoencoder_kl_qwenimage import AutoencoderKLQwenImage as VAE
    elif config["_class_name"] == "AutoencoderKL":
        from diffusers import AutoencoderKL as VAE
    else:
        raise ValueError(f"Unsupported decoder {config['_class_name']}")
    vae = VAE.from_pretrained(snapshot / "vae").to("cuda").eval().requires_grad_(False)
    head = vae.decoder.conv_out
    if head.out_channels != 4:
        raise ValueError("The checkpoint must decode RGBA")
    head.requires_grad_(True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=8e-5, weight_decay=0)
    # Keep the frozen features and trainable projection in FP32 for this small pilot.
    state_path = run / "progress.pt"
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        start, best, baseline, original_test, best_state = (state[k] for k in ("step", "best", "baseline", "original_test", "best_state"))
    else:
        start = 0
        baseline = evaluate(vae, temporal, VALIDATION, "cuda")
        original_test = evaluate(vae, temporal, TEST, "cuda")
        best, best_state = float("inf"), None
    for step in range(start + 1, STEPS + 1):
        target = tensor(step, 256).to("cuda")
        optimizer.zero_grad(set_to_none=True)
        loss = score(errors(reconstruct(vae, target, temporal), target))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        loss.backward()
        optimizer.step()
        if step % 40 == 0:
            metrics = evaluate(vae, temporal, VALIDATION, "cuda")
            print(json.dumps({"step": step, "validation": metrics}), flush=True)
            if score(metrics) < best:
                best = score(metrics)
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            tmp = run / "progress.tmp"
            torch.save(dict(step=step, head=head.state_dict(), optimizer=optimizer.state_dict(), best=best,
                            best_state=best_state, baseline=baseline, original_test=original_test), tmp)
            tmp.replace(state_path)
            commit()
    if best_state is None:
        raise RuntimeError("No finite validation checkpoint")
    weights = run / "decoder.safetensors"
    save_file(best_state, str(weights), metadata={"base": BASE, "revision": meta["revision"], "module": "decoder.conv_out"})
    head.load_state_dict(load_file(str(weights)), strict=True)
    tested = evaluate(vae, temporal, TEST, "cuda")
    report = dict(meta, test_examples=len(TEST), baseline=original_test, candidate=tested,
                  improved=all(tested[k] < original_test[k] for k in tested),
                  validation_score=best, baseline_validation_score=score(baseline))
    tmp = run / "metrics.tmp"
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(run / "metrics.json")
    commit()
    return report
