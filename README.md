<div align="center">

# Layars-1

A tuned RGBA decoder for cleaner transparency in Ming layer generation.

[![CI](https://github.com/Gitguy268/layars-1/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitguy268/layars-1/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/weights-Hugging%20Face-yellow)](https://huggingface.co/Lucasgitguy-co/Layars-1)

</div>

Layars-1 adapts the RGBA decoder in [Ming-Image-0.2-Design-Layer](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer). The experiment targets transparency around antialiased lettering, strokes and translucent shapes. The trainable weights are the final convolution of the pretrained decoder. At inference Ming predicts the layers and the tuned decoder renders them.

## Weights

The trained weights are on [Hugging Face](https://huggingface.co/Lucasgitguy-co/Layars-1), with [GGUF](https://huggingface.co/Lucasgitguy-co/Layars-1-GGUF) and [MLX](https://huggingface.co/Lucasgitguy-co/Layars-1-MLX) versions. To put them where the code expects them, run this from the project folder (`pip install huggingface_hub` gives you `hf`):

```sh
hf download Lucasgitguy-co/Layars-1 --include "runs/*" --local-dir .
```

## Train on Modal

From the project directory, use an authenticated Modal CLI.

```sh
modal run modal_train.py --run-id decoder-pilot-01
```

The job downloads the base VAE into a Modal Volume, renders its training data on demand and uses one L4 with a 60-minute function timeout. It records the resolved base model and upstream code revisions. The same run ID resumes from the most recent 40-step checkpoint or retrieves a completed remote result. Use a fresh ID for a different experiment.

The local result is written to `runs/decoder-pilot-01/`. It contains `decoder.safetensors`, `run.json` and `metrics.json`. The Modal Volume is `layars-1-training`. Your input images are unnecessary for training.

## Evaluate the decoder

The pilot uses 240 synthetic training layers, 16 separate validation layers for checkpoint selection and 32 separate test layers. All examples are 256 pixels square. The reference and candidate use the same test images and deterministic posterior modes. The report gives mean absolute error in alpha, edge-weighted alpha and visible RGB composited onto black and white. Lower is better for each metric. The report marks the candidate improved only when all three held-out means decrease. These measurements cover decoder reconstruction on synthetic graphics. Semantic layer selection and character rigging require separate end-to-end evaluation.

## Decompose an image

Use a CUDA environment with the upstream inference dependencies. The base model card lists an 80 GiB GPU for the full pipeline. The example uses the revisions recorded by the trainer.

```sh
git clone https://github.com/inclusionAI/Ming-Image.git
git -C Ming-Image checkout "$(python -c 'import json; print(json.load(open("runs/decoder-pilot-01/run.json"))["code_revision"])')"
python -m pip install -r Ming-Image/requirements.txt
python decompose.py --bundle runs/decoder-pilot-01 --ming-code Ming-Image \
  --input-image poster.png --num-layers 4 --output-dir poster-layers
```

The output directory receives one RGBA PNG per layer. For an explicit layer plan or bounding boxes, supply a Ming layer specification with `--prompt plan.txt` in place of the layer count.
