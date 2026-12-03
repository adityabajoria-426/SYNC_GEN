"""Rebuild the batch-one desktop graph from the upstream checkpoint and source archive.

Invoke in a clean conversion environment. The research release already ships this graph.
"""

import argparse
import hashlib
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
import torch
import onnxruntime as ort


def verify(path, expected):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Upstream file hash mismatch: {path}")


def _reconstruct(*args):
    return np._core.multiarray._reconstruct(*args)


# The training RNG in the upstream file uses the NumPy 1.x spelling.
_reconstruct.__module__ = "numpy.core.multiarray"


def export(source, checkpoint, output):
    if Path(output).exists():
        raise FileExistsError(output)
    verify(source, "6a40f1e7f1fcaffed7da1f7147603c185900c2fd6ab044396fc41d58aab7c208")
    verify(
        checkpoint, "e1781b773d35fde95a7111b0156397cb0fca653f46c6fd5b8e2db775b2d6cc77"
    )
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with ZipFile(source) as archive:
            for name in archive.namelist():
                if name.startswith(
                    (
                        "stylegan3/torch_utils/",
                        "stylegan3/training/",
                        "stylegan3/dnnlib/",
                    )
                ) and name.endswith(".py"):
                    archive.extract(name, tmp)
        root = tmp / "stylegan3"
        sys.path.insert(0, str(root))
        # This graph is fixed to batch one and 256 px. Materialize the fixed channel
        # count so ONNX can export depthwise filter shapes in the resampler.
        p = root / "torch_utils/ops/upfirdn2d.py"
        p.write_text(
            p.read_text().replace("in_width = x.shape", "in_width = map(int, x.shape)")
        )
        # Factor sum_h,w(weight**2 * style**2) into a constant per-channel
        # energy and a matrix product. The spatial reduction can then be folded offline.
        p = root / "training/networks_stylegan2.py"
        s = p.read_text().replace(
            "if demodulate or fused_modconv:", "if fused_modconv:", 1
        )
        s = s.replace(
            "    if demodulate:\n        dcoefs = (w.square()",
            "    if demodulate and not fused_modconv:\n"
            "        dcoefs = (styles.square() @ weight.square().sum(dim=(2, 3)).T + 1e-8).rsqrt()\n"
            "    elif demodulate:\n        dcoefs = (w.square()",
            1,
        )
        p.write_text(s)
        from training.networks_stylegan2 import Generator
        from torch_utils.ops import fma

        model = Generator(
            z_dim=512,
            c_dim=0,
            w_dim=512,
            img_resolution=256,
            img_channels=1,
            mapping_kwargs={"num_layers": 8},
        )
        with torch.serialization.safe_globals(
            [_reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32))]
        ):
            state = torch.load(
                checkpoint, map_location="cpu", mmap=True, weights_only=True
            )
        model.load_state_dict(state["modules"]["G_ema"])
        del state
        model.eval().requires_grad_(False)

        class Fixed(torch.nn.Module):
            def __init__(self, generator):
                super().__init__()
                self.model = generator

            def forward(self, z):
                return self.model(
                    z, None, noise_mode="const", force_fp32=True, fused_modconv=False
                )

        z = torch.from_numpy(
            np.random.default_rng(42).standard_normal((1, 512), dtype=np.float32)
        )
        with torch.no_grad():
            reference = model(z, None, noise_mode="const", force_fp32=True).numpy()
            fma.fma = lambda a, b, c: a * b + c
            raw = tmp / "raw.onnx"
            torch.onnx.export(
                Fixed(model).eval(),
                (z,),
                str(raw),
                opset_version=17,
                input_names=["z"],
                output_names=["image"],
                do_constant_folding=True,
            )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.optimized_model_filepath = str(tmp / "portable.onnx")
        ort.InferenceSession(
            str(raw), sess_options=options, providers=["CPUExecutionProvider"]
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        portable = ort.InferenceSession(
            str(tmp / "portable.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        np.testing.assert_allclose(
            portable.run(["image"], {"z": z.numpy()})[0],
            reference,
            atol=1e-4,
            rtol=1e-4,
        )
        import shutil

        with Path(output).open("xb") as dst, (tmp / "portable.onnx").open("rb") as src:
            shutil.copyfileobj(src, dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source_zip")
    p.add_argument("rank0_checkpoint")
    p.add_argument("output")
    args = p.parse_args()
    export(args.source_zip, args.rank0_checkpoint, args.output)
