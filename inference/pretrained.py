"""Generate grayscale chest X-rays from pinned, public DreamBooth checkpoints.

A session keeps the pipeline and its fixed class prompt resident between images.
Run 'python -m inference.pretrained --help' for the command-line interface.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import diffusers
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
import numpy as np
from PIL import Image, PngImagePlugin
import torch


from inference.checkpoints import MODELS, PRESETS


class Generator:
    """Keep one class checkpoint in memory and reuse its encoded prompt."""

    def __init__(self, label="NORMAL", device="auto", cpu_bf16=False, cache_dir=None):
        if label not in MODELS:
            raise ValueError(f"Choose a class from {list(MODELS)}")
        self.label = label
        self.repo, self.revision, prompt = MODELS[label]
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device not in {"cpu", "cuda"} or (
            device == "cuda" and not torch.cuda.is_available()
        ):
            raise ValueError("Choose an available CPU or NVIDIA CUDA runtime")
        self.device = device
        dtype = (
            torch.float16
            if device == "cuda"
            else torch.bfloat16
            if cpu_bf16
            else torch.float32
        )
        self.dtype = str(dtype)
        start = perf_counter()
        self.pipe = StableDiffusionPipeline.from_pretrained(
            self.repo,
            revision=self.revision,
            cache_dir=cache_dir,
            torch_dtype=dtype,
            use_safetensors=True,
            low_cpu_mem_usage=True,
        ).to(device)
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config, algorithm_type="dpmsolver++", solver_order=2
        )
        self.pipe.set_progress_bar_config(disable=True)
        with torch.inference_mode():
            self.positive, self.negative = self.pipe.encode_prompt(
                prompt, device, 1, True
            )
        self._sync()
        self.load_seconds = perf_counter() - start

    def _sync(self):
        if self.device == "cuda":
            torch.cuda.synchronize()

    @torch.inference_mode()
    def generate(self, seed, preset="balanced"):
        if preset not in PRESETS or not 0 <= seed < 2**63:
            raise ValueError("Choose a listed preset and a seed between 0 and 2**63-1")
        self._sync()
        start = perf_counter()
        result = self.pipe(
            prompt_embeds=self.positive,
            negative_prompt_embeds=self.negative,
            generator=torch.Generator(device="cpu").manual_seed(seed),
            num_inference_steps=PRESETS[preset],
            guidance_scale=4.0,
            height=512,
            width=512,
            output_type="np",
        )
        if result.nsfw_content_detected and any(result.nsfw_content_detected):
            raise ValueError("Image withheld by the checkpoint pipeline")
        pixels = result.images[0]
        if not np.isfinite(pixels).all() or np.ptp(pixels) == 0:
            raise FloatingPointError("The checkpoint produced unusable pixels")
        image = Image.fromarray(
            (pixels.clip(0, 1) * 255).round().astype("uint8")
        ).convert("L")
        self._sync()
        metadata = {
            "source": "synthetic",
            "requested_label": self.label,
            "view": "UNKNOWN",
            "model": self.repo,
            "revision": self.revision,
            "prompt": MODELS[self.label][2],
            "solver": "DPM-Solver++ multistep, order 2",
            "seed": seed,
            "preset": preset,
            "steps": PRESETS[preset],
            "guidance": 4.0,
            "size": [512, 512],
            "torch": str(torch.__version__),
            "diffusers": diffusers.__version__,
            "dtype": self.dtype,
            "device": self.device,
            "hardware": torch.cuda.get_device_name()
            if self.device == "cuda"
            else "CPU",
            "threads": torch.get_num_threads(),
            "load_seconds": self.load_seconds,
            "image_seconds": perf_counter() - start,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        return image, metadata


def save_image(folder, image, metadata):
    """Save a display-range PNG with research provenance retained inside the image."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = (
        folder
        / f"synthetic_{metadata['requested_label']}_{metadata['preset']}_{metadata['seed']}_{uuid4().hex[:10]}.png"
    )
    text = PngImagePlugin.PngInfo()
    text.add_text("Description", "Synthetic research chest X-ray")
    text.add_text("generation", json.dumps(metadata))
    with path.open("xb") as stream:
        image.save(stream, format="PNG", pnginfo=text)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--label", choices=MODELS, default="NORMAL")
    parser.add_argument("--preset", choices=PRESETS, default="balanced")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--cpu-bf16",
        action="store_true",
        help="Opt in on CPUs with native bfloat16 support",
    )
    parser.add_argument("--threads", type=int, help="CPU worker threads")
    parser.add_argument(
        "--cache-dir", type=Path, help="Persistent Hugging Face model cache"
    )
    args = parser.parse_args()
    if args.count < 1 or args.seed < 0 or args.seed + args.count > 2**63:
        parser.error("Provide a positive count and valid seed range")
    if args.threads is not None:
        if args.threads < 1:
            parser.error("Threads must be positive")
        torch.set_num_threads(args.threads)
    session = Generator(args.label, args.device, args.cpu_bf16, args.cache_dir)
    print(f"Model ready in {session.load_seconds:.2f} s", flush=True)
    for seed in range(args.seed, args.seed + args.count):
        image, record = session.generate(seed, args.preset)
        path = save_image(args.output, image, record)
        print(f"{path}  {record['image_seconds']:.2f} s/image", flush=True)


if __name__ == "__main__":
    main()
