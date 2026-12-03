"""Evaluation uses fixed, pretrained features. No substitute random-weight models."""

import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from common import digest_file, manifest, pixels


def comparison_info(synthetic):
    return json.loads((Path(synthetic).parent / "generation.json").read_text())


def cohorts(real, synthetic, split):
    a = manifest(real, "real", split)
    b = manifest(synthetic, "synthetic")
    info = comparison_info(synthetic)
    external = info.get("provenance") == "external_pretrained"
    reference_key = (
        "reference_manifest_sha256" if external else "training_manifest_sha256"
    )
    if info.get(reference_key) != digest_file(real) or info[
        "manifest_sha256"
    ] != digest_file(synthetic):
        raise ValueError(
            "Synthetic collection and real cohort have incompatible provenance"
        )
    if external:
        # Only the label is conditioned. Pool true views for matching, retaining source metadata.
        a = [dict(row, view="UNKNOWN") for row in a]
    return a, b


def comparison_protocol(synthetic):
    info = comparison_info(synthetic)
    return {
        k: info[k]
        for k in ("provenance", "view_comparison", "population", "preset")
        if k in info
    }


class Features:
    def __init__(self, name, device, weights=None):
        self.name, self.device = name, device
        self.weight_hash = None
        if name == "inception":
            from torch_fidelity.feature_extractor_inceptionv3 import (
                FeatureExtractorInceptionV3,
                URL_INCEPTION_V3,
            )

            self.model = FeatureExtractorInceptionV3(
                "inception-v3-compat", ["2048"], feature_extractor_weights_path=weights
            )
            self.weight_hash = digest_file(
                weights
                or Path(torch.hub.get_dir())
                / "checkpoints"
                / URL_INCEPTION_V3.split("/")[-1]
            )
        elif name == "xrv":
            import torchxrayvision as xrv

            key = "densenet121-res224-all"
            self.model = xrv.models.DenseNet(weights=key, cache_dir=weights)
            self.weight_hash = digest_file(
                xrv.models.get_weights(key, cache_dir=weights)
            )
        elif name != "thumbnail":
            raise ValueError(f"Unknown feature encoder {name}")
        if name != "thumbnail":
            self.model.eval().to(device)

    @torch.inference_mode()
    def __call__(self, rows, batch=16):
        result = []
        for start in range(0, len(rows), batch):
            imgs = [pixels(r) for r in rows[start : start + batch]]
            if self.name == "thumbnail":
                a = np.stack(
                    [
                        np.asarray(
                            Image.fromarray(i.astype(np.float32) / 65535).resize(
                                (32, 32), Image.Resampling.BILINEAR
                            )
                        ).reshape(-1)
                        for i in imgs
                    ]
                )
            elif self.name == "inception":
                x = torch.from_numpy(
                    np.stack([(i >> 8).astype("uint8") for i in imgs])
                )[:, None].to(self.device)
                a = self.model(x.repeat(1, 3, 1, 1))[0].cpu().numpy()
            else:
                x = torch.from_numpy(
                    np.stack([i.astype(np.float32) / 32767.5 - 1 for i in imgs])
                )[:, None].to(self.device)
                a = self.model.features2(x * 1024).cpu().numpy()
            result.append(a)
        features = np.concatenate(result)
        if not np.isfinite(features).all():
            raise ValueError("Nonfinite features")
        return features
