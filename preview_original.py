"""Preview available original model weights on CPU. Accept the full project ZIP or use the file picker."""

import argparse
from datetime import datetime
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from zipfile import ZipFile

WEIGHTS = ("cvae_xray.pt", "denoiser_xray.pt", "cgan_xray.pt")


def preview(project, output):
    from inference.baseline import sample
    from common import new_directory
    import torch

    torch.set_num_threads(min(4, torch.get_num_threads()))
    with ZipFile(project) as z, tempfile.TemporaryDirectory() as tmp:
        found = {}
        for info in z.infolist():
            member = PurePosixPath(info.filename.replace("\\", "/"))
            if (
                "__MACOSX" in member.parts
                or member.name not in WEIGHTS
                or member.parent.name.casefold() != "checkpoints"
            ):
                continue
            if member.name in found:
                raise ValueError(
                    f"Multiple copies of {member.name}. Choose the intended checkpoint with python -m inference.baseline instead."
                )
            if not 0 < info.file_size <= 512 * 1024**2:
                raise ValueError(f"Unexpected checkpoint size for {member.name}")
            target = Path(tmp) / member.name
            with z.open(info) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            found[member.name] = target
        if not ({"cvae_xray.pt", "cgan_xray.pt"} & found.keys()):
            raise ValueError(
                "No original X-ray generator weights were found in checkpoints/. Select the full project ZIP, or follow the training instructions in README.md."
            )
        with new_directory(output) as out:
            if "cvae_xray.pt" in found:
                sample(
                    "cvae",
                    found["cvae_xray.pt"],
                    out / "cvae",
                    found.get("denoiser_xray.pt"),
                    per_class=4,
                    batch=2,
                )
            if "cgan_xray.pt" in found:
                sample(
                    "cgan", found["cgan_xray.pt"], out / "cgan", per_class=4, batch=2
                )
    return Path(output).resolve()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", nargs="?", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    use_picker = args.project is None
    if use_picker:
        from tkinter import Tk, filedialog

        root = Tk()
        root.withdraw()
        selected = filedialog.askopenfilename(
            title="Select your original Synthatic Image Gen.zip",
            filetypes=[("ZIP archives", "*.zip")],
        )
        root.destroy()
        if not selected:
            return
        args.project = Path(selected)
    path = preview(
        args.project,
        args.output
        or args.project.parent
        / ("XRay_preview_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")),
    )
    print(f"Preview saved in {path}")
    if use_picker:
        import os

        if os.name == "nt":
            os.startfile(path)


if __name__ == "__main__":
    main()
