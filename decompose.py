"""Run the pinned Ming inference pipeline with the Layars-1 decoder."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--ming-code", type=Path, required=True)
    parser.add_argument("--input-image", type=Path, required=True)
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt", type=Path, help="Ming layer specification text file")
    prompts.add_argument("--num-layers", type=int)
    parser.add_argument("--resolution", type=int, choices=[512, 1024], default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((args.bundle / "run.json").read_text())
    rev = subprocess.check_output(["git", "-C", args.ming_code, "rev-parse", "HEAD"], text=True).strip()
    if meta["code_revision"] != rev:
        raise ValueError(f"Check out Ming-Image revision {meta['code_revision']}")
    from safetensors import safe_open
    import torch

    with safe_open(str(args.bundle / "decoder.safetensors"), "pt") as f:
        info = f.metadata()
        if info["base"] != meta["base"] or info["revision"] != meta["revision"] or info["module"] != "decoder.conv_out":
            raise ValueError("Decoder weights and run metadata do not match")
        weights = {key: f.get_tensor(key) for key in f.keys()}
    sys.path.insert(0, str(args.ming_code.resolve()))
    import infer

    if not args.input_image.is_file():
        raise FileNotFoundError(args.input_image)
    prompt = args.prompt.read_text() if args.prompt else f"Decompose this image into {args.num_layers} layers."
    count = infer.parse_num_layers(prompt) if args.prompt else args.num_layers
    checkpoint = infer.resolve_model_directory(meta["base"], revision=meta["revision"])
    profile = infer.load_checkpoint_capabilities(checkpoint)
    profile.validate_task("layer-decompose", has_reference_image=True, num_layers=count)
    options = SimpleNamespace(processor=None, dtype="bfloat16", attn_implementation="eager",
                              device="cuda:0", device_map="balanced", num_gpus=1)
    model, processor = infer.load_model_and_processor(checkpoint, options)
    model.diffusion_loss.vae.decoder.conv_out.load_state_dict(weights, strict=True)
    with torch.inference_mode():
        images = infer.run_generation(model.eval(), processor, profile, task="layer-decompose",
                                      prompt=prompt, input_image=args.input_image, resolution=args.resolution,
                                      sampling=profile.resolve_sampling_parameters(steps=12, cfg=2.0),
                                      seed=args.seed, num_layers=count, dtype=torch.bfloat16)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for path in infer._save_outputs(images, args.output_dir, "layer-decompose"):
        print(path)


if __name__ == "__main__":
    main()
