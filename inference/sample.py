"""Export a seeded, class/view-conditioned collection of 16-bit synthetic PNGs."""

import argparse

import numpy as np
import torch
from PIL import Image
from common import digest_file, grid, json_out, new_directory, sha, write_rows
from models.flow import FlowUNet, integrate
from training.dataset import choose_device


def sample(
    checkpoint,
    output,
    per_condition=100,
    steps=32,
    guidance=1.0,
    seed=700,
    batch=4,
    label=None,
    view=None,
    device_name="auto",
):
    if min(batch, per_condition) < 1:
        raise ValueError("Positive batch and count required")
    device = choose_device(device_name)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    c, labels, views = saved["config"], saved["labels"], saved["views"]
    if guidance != 1.0 and c["condition_dropout"] == 0:
        raise ValueError("Guidance requires training with condition dropout")
    model = FlowUNet(c["base"], len(labels), len(views)).to(device).eval()
    model.load_state_dict(saved["ema"])
    pairs = [
        (l, v)
        for l, v in saved["observed"]
        if (not label or label == l) and (not view or view == v)
    ]
    if not pairs:
        raise ValueError(
            f"No training support for that condition. Observed {saved['observed']}"
        )
    rows, tiles = [], []
    with new_directory(output) as out:
        for l, v in pairs:
            combo = (
                saved["observed"].index((l, v))
                if (l, v) in saved["observed"]
                else saved["observed"].index([l, v])
            )
            for start in range(0, per_condition, batch):
                n = min(batch, per_condition - start)
                seeds = [seed + combo * 1_000_000_000 + start + j for j in range(n)]
                noise = torch.stack(
                    [
                        torch.randn(
                            (1, c["size"], c["size"]),
                            device=device,
                            generator=torch.Generator(device=device).manual_seed(s),
                        )
                        for s in seeds
                    ]
                )
                y = torch.full((n,), labels[l], device=device)
                pos = torch.full((n,), views[v], device=device)
                raw = integrate(model, noise, y, pos, steps, guidance)
                if not torch.isfinite(raw).all():
                    raise FloatingPointError("Nonfinite generated image")
                clipped = ((raw.abs() > 1).float().mean((1, 2, 3))).cpu().tolist()
                images = (
                    ((raw.clamp(-1, 1) + 1) * 32767.5)
                    .round()
                    .cpu()
                    .numpy()
                    .astype(np.uint16)
                )
                for j, img in enumerate(images[:, 0]):
                    filename = f"synthetic_{l}_{v}_{seeds[j]}.png"
                    Image.fromarray(img).save(out / filename)
                    rows.append(
                        dict(
                            path=filename,
                            source="synthetic",
                            label=l,
                            view=v,
                            seed=seeds[j],
                            pixel_sha256=sha(img.tobytes()),
                            clipped_fraction=clipped[j],
                        )
                    )
                    if start + j < 3:
                        tiles.append((img, f"{l} {v}"))
        write_rows(out / "manifest.csv", rows)
        grid(out / "preview.jpg", tiles)
        json_out(
            out / "generation.json",
            dict(
                model=saved["version"],
                checkpoint_sha256=digest_file(checkpoint),
                training_manifest_sha256=saved["manifest_sha256"],
                training_step=saved["step"],
                solver="heun",
                steps=steps,
                guidance=guidance,
                seed=seed,
                device=str(device),
                manifest_sha256=digest_file(out / "manifest.csv"),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("output")
    p.add_argument("--per-condition", type=int, default=100)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--guidance", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=700)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--label")
    p.add_argument("--view")
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    sample(
        a.checkpoint,
        a.output,
        a.per_condition,
        a.steps,
        a.guidance,
        a.seed,
        a.batch,
        a.label,
        a.view,
        a.device,
    )
