"""Generate raw V3 and optional paired denoised scans from original-format checkpoints."""

import argparse
import importlib

import numpy as np
from PIL import Image
import torch

from common import digest_file, grid, json_out, new_directory, sha, write_rows

# Keep the extracted project tree byte-identical; its models package uses relative imports.
old = importlib.import_module("legacy.source.Synthatic Image Gen.models")
LABELS = ("NORMAL", "PNEUMONIA")


def load_model(path, kind, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if kind == "cvae":
        model = old.CVAEXRay(
            image_size=state.get("image_size", 128),
            latent_dim=state.get("latent_dim", 128),
            embed_dim=state.get("embed_dim", 16),
            num_classes=state.get("num_classes", 2),
        )
    elif kind == "cgan":
        model = old.CGANGenerator(
            image_size=state.get("image_size", 128),
            noise_dim=state.get("noise_dim", 100),
            embed_dim=state.get("embed_dim", 16),
            num_classes=state.get("num_classes", 2),
        )
    elif kind == "denoiser":
        model = old.UNetDenoiser(
            in_channels=1, base_channels=state.get("base_channels", 32)
        )
    else:
        raise ValueError(f"Unknown model {kind}")
    model.load_state_dict(state["generator_state" if kind == "cgan" else "model_state"])
    provenance = state.get("xrgen_training", {})
    if provenance and provenance["kind"] != kind:
        raise ValueError("Checkpoint kind mismatch")
    return model.eval().to(device), provenance


@torch.inference_mode()
def sample(
    kind,
    checkpoint,
    output,
    denoiser=None,
    per_class=16,
    seed=700,
    batch=4,
    device_name="cpu",
):
    if min(batch, per_class) < 1 or kind not in {"cvae", "cgan"}:
        raise ValueError("Choose CVAE or cGAN and positive sample counts")
    from training.dataset import choose_device

    device = choose_device(device_name)
    model, fit = load_model(checkpoint, kind, device)
    restorer = None
    if denoiser:
        if kind != "cvae":
            raise ValueError("The paired restoration experiment is defined for CVAE")
        restorer, dfit = load_model(denoiser, "denoiser", device)
        if (fit.get("manifest_sha256"), fit.get("view")) != (
            dfit.get("manifest_sha256"),
            dfit.get("view"),
        ):
            raise ValueError(
                "Generator and restorer have different training provenance"
            )
    width = model.latent_dim if kind == "cvae" else model.noise_dim
    tags = ["raw", "denoised"] if restorer is not None else ["raw"]
    with new_directory(output) as out:
        rows = {tag: [] for tag in tags}
        tiles = {tag: [] for tag in tags}
        ck_sha = digest_file(checkpoint)
        den_sha = digest_file(denoiser) if denoiser else None
        for tag in tags:
            (out / tag).mkdir()
        for label_i, label in enumerate(LABELS):
            for start in range(0, per_class, batch):
                count = min(batch, per_class - start)
                seeds = [
                    seed + label_i * 1_000_000_000 + start + i for i in range(count)
                ]
                z = torch.stack(
                    [
                        torch.randn(width, generator=torch.Generator().manual_seed(s))
                        for s in seeds
                    ]
                ).to(device)
                y = torch.full((count,), label_i, dtype=torch.long, device=device)
                raw = model.decode(z, y) if kind == "cvae" else (model(z, y) + 1) * 0.5
                outputs = {"raw": raw}
                if restorer is not None:
                    outputs["denoised"] = restorer(raw)
                raw_hashes = []
                for tag, images in outputs.items():
                    if not torch.isfinite(images).all():
                        raise ValueError("Non-finite output from checkpoint")
                    quantized = (
                        (images[:, 0].clamp(0, 1) * 65535)
                        .round()
                        .cpu()
                        .numpy()
                        .astype(np.uint16)
                    )
                    for i, img in enumerate(quantized):
                        name = f"synthetic_{label}_{seeds[i]}.png"
                        digest = sha(img.tobytes())
                        if tag == "raw":
                            raw_hashes.append(digest)
                        Image.fromarray(img).save(out / tag / name)
                        rows[tag].append(
                            dict(
                                path=name,
                                source="synthetic",
                                label=label,
                                view=fit.get("view", "UNKNOWN"),
                                seed=seeds[i],
                                pixel_sha256=digest,
                                raw_pixel_sha256=raw_hashes[i],
                            )
                        )
                        if start + i < 4:
                            tiles[tag].append((img, f"{label} {tag}"))
        for tag in tags:
            dest = out / tag
            write_rows(dest / "manifest.csv", rows[tag])
            grid(dest / "preview.jpg", tiles[tag])
            json_out(
                dest / "generation.json",
                dict(
                    model="v3-" + kind,
                    branch=tag,
                    checkpoint_sha256=ck_sha,
                    denoiser_sha256=den_sha if tag == "denoised" else None,
                    training_manifest_sha256=fit.get("manifest_sha256"),
                    provenance="matched_retraining" if fit else "historical_unverified",
                    manifest_sha256=digest_file(dest / "manifest.csv"),
                    seed=seed,
                    device=str(device),
                ),
            )
        if restorer is not None:
            grid(
                out / "paired_preview.jpg",
                [
                    tile
                    for pair in zip(tiles["raw"], tiles["denoised"])
                    for tile in pair
                ],
                columns=2,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["cvae", "cgan"])
    p.add_argument("checkpoint")
    p.add_argument("output")
    p.add_argument("--denoiser")
    p.add_argument("--per-class", type=int, default=16)
    p.add_argument("--seed", type=int, default=700)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    sample(
        a.kind,
        a.checkpoint,
        a.output,
        a.denoiser,
        a.per_class,
        a.seed,
        a.batch,
        a.device,
    )
