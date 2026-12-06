"""Run a bounded decoder fine-tune and retrieve its weights and metrics."""
import json
import re
from pathlib import Path
from uuid import uuid4

import modal

app = modal.App("layars-1")
volume = modal.Volume.from_name("layars-1-training", create_if_missing=True)
root = Path(__file__).resolve().parent
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgomp1")
    .pip_install("torch==2.6.0", "diffusers==0.36.0", "accelerate==1.10.1",
                 "huggingface_hub==0.34.4", "safetensors==0.6.2",
                 "numpy==1.26.4", "pillow==10.4.0")
    .env({"HF_HOME": "/storage/hf", "PYTHONPATH": "/project"})
    .add_local_file(root / "layers.py", "/project/layers.py")
    .add_local_file(root / "train.py", "/project/train.py")
)


@app.function(image=image, gpu="L4", timeout=3600, max_containers=1, volumes={"/storage": volume})
def fit(run_id: str):
    import subprocess
    import tempfile
    from train import train

    if not re.fullmatch(r"[a-z0-9-]{1,64}", run_id):
        raise ValueError("Invalid run ID")
    volume.reload()
    run = Path("/storage/runs") / run_id
    run.mkdir(parents=True, exist_ok=True)
    if not (run / "metrics.json").exists():
        with tempfile.TemporaryDirectory() as upstream:
            repo = "https://github.com/inclusionAI/Ming-Image.git"
            revision = "HEAD"
            if (run / "run.json").exists():
                revision = json.loads((run / "run.json").read_text())["code_revision"]
            subprocess.run(["git", "init", "-q", upstream], check=True)
            git = ["git", "-C", upstream]
            subprocess.run(git + ["remote", "add", "origin", repo], check=True)
            subprocess.run(git + ["config", "remote.origin.promisor", "true"], check=True)
            subprocess.run(git + ["config", "remote.origin.partialclonefilter", "blob:none"], check=True)
            subprocess.run(git + ["fetch", "--depth=1", "--filter=blob:none", "origin", revision], check=True)
            subprocess.run(git + ["sparse-checkout", "set", "diffusion"], check=True)
            subprocess.run(git + ["checkout", "--detach", "FETCH_HEAD"], check=True)
            train(run, upstream, volume.commit)
    return {f: (run / f).read_bytes() for f in ("decoder.safetensors", "run.json", "metrics.json")}


@app.local_entrypoint()
def main(run_id: str = "", output_dir: str = ""):
    import tempfile

    run_id = run_id or uuid4().hex[:12]
    parent = Path(output_dir) if output_dir else root / "runs"
    dest = parent / run_id
    if not re.fullmatch(r"[a-z0-9-]{1,64}", run_id):
        raise ValueError("Invalid run ID")
    if dest.exists():
        raise FileExistsError(dest)
    print(f"Layars-1 run ID {run_id}", flush=True)
    files = fit.remote(run_id)
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()
        for name, payload in files.items():
            (bundle / name).write_bytes(payload)
        bundle.rename(dest)
    print(files["metrics.json"].decode(), flush=True)
    print(dest.resolve())
