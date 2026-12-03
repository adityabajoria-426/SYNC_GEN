"""One-pass, unconditional grayscale X-ray generation on a laptop CPU."""

import argparse
from pathlib import Path
import json
import os
import secrets
from time import perf_counter

import numpy as np
import onnxruntime as ort
from PIL import Image, PngImagePlugin


MODEL = Path(__file__).resolve().parents[1] / "models" / "desktop" / "chest256.onnx"
REPO = "Purino/stylegan2-ada-chest-xray-pneumonia-256-gray-scratch"
REVISION = "9f6e759670e129ee426771126411973e5fedc3c0"


class DesktopGenerator:
    """Keep the ONNX session warm; each seed selects a new latent vector."""

    def __init__(self, threads=None, model=MODEL):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads or min(4, os.cpu_count() or 1)
        options.inter_op_num_threads = 1
        start = perf_counter()
        self.session = ort.InferenceSession(
            str(model), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.load_seconds = perf_counter() - start
        self.threads = options.intra_op_num_threads

    def generate(self, seed):
        if not 0 <= seed < 2**63:
            raise ValueError("Choose a seed between 0 and 2**63-1")
        start = perf_counter()
        z = np.random.default_rng(seed).standard_normal((1, 512), dtype=np.float32)
        pixels = self.session.run(["image"], {"z": z})[0][0, 0]
        if (
            pixels.shape != (256, 256)
            or not np.isfinite(pixels).all()
            or np.ptp(pixels) == 0
        ):
            raise ValueError("The generator produced unusable pixels")
        image = Image.fromarray(
            np.rint((pixels + 1) * 127.5).clip(0, 255).astype(np.uint8)
        )
        record = dict(
            source="synthetic",
            requested_label=None,
            view="UNKNOWN",
            seed=seed,
            model=REPO,
            revision=REVISION,
            checkpoint_nimg=500000,
            resolution=256,
            device="CPU",
            threads=self.threads,
            runtime=ort.__version__,
            truncation_psi=1.0,
            noise_mode="const",
            load_seconds=self.load_seconds,
            image_seconds=perf_counter() - start,
        )
        return image, record


def save_png(path, image, record):
    tags = PngImagePlugin.PngInfo()
    tags.add_text(
        "Description", "Synthetic research chest X-ray, unconditional generator"
    )
    tags.add_text("generation", json.dumps(record))
    image.save(path, format="PNG", pnginfo=tags)


def desktop():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from PIL import ImageTk

    window = tk.Tk()
    window.title("Synthetic chest X-ray generator")
    frame = ttk.Frame(window, padding=18)
    frame.pack(fill="both", expand=True)
    ttk.Label(frame, text="Synthetic chest X-ray", font=("Segoe UI", 16)).pack()
    preview = ttk.Label(frame)
    preview.pack(pady=8)
    status = tk.StringVar(value="Loading the generator…")
    ttk.Label(frame, textvariable=status).pack()
    ttk.Label(
        frame, text="256 × 256 grayscale  •  Research preview  •  Unlabeled"
    ).pack(pady=4)
    controls = ttk.Frame(frame)
    controls.pack(pady=6)
    model = None
    image = record = None

    def generate():
        nonlocal model, image, record
        try:
            if model is None:
                model = DesktopGenerator()
            image, record = model.generate(secrets.randbits(31))
            picture = ImageTk.PhotoImage(image)
            preview.configure(image=picture)
            preview.image = picture
            status.set(
                f"Seed {record['seed']}    |    {record['image_seconds']:.2f} seconds"
            )
            save_button.configure(state="normal")
        except Exception as error:
            status.set("Image generation stopped")
            messagebox.showerror("Generator", str(error), parent=window)
        finally:
            generate_button.configure(state="normal")

    def request_image():
        generate_button.configure(state="disabled")
        status.set("Generating…")
        window.after(30, generate)

    def save():
        if image is None:
            return
        path = filedialog.asksaveasfilename(
            parent=window,
            defaultextension=".png",
            initialfile=f"synthetic_chest_{record['seed']}.png",
            filetypes=[("PNG image", "*.png")],
        )
        if path:
            try:
                save_png(path, image, record)
            except OSError as error:
                messagebox.showerror("Save PNG", str(error), parent=window)

    generate_button = ttk.Button(
        controls, text="Generate another", command=request_image
    )
    generate_button.pack(side="left", padx=4)
    save_button = ttk.Button(controls, text="Save PNG…", command=save, state="disabled")
    save_button.pack(side="left", padx=4)
    window.after(50, request_image)
    window.mainloop()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output",
        type=Path,
        help="Generate into this new PNG instead of opening the window",
    )
    p.add_argument("--seed", type=int)
    args = p.parse_args()
    if args.output is None:
        desktop()
    else:
        if args.output.exists():
            p.error("Choose a new output path")
        generator = DesktopGenerator()
        image, record = generator.generate(
            args.seed if args.seed is not None else secrets.randbits(31)
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as file:
            save_png(file, image, record)
        print(
            f"Created {args.output}; model setup {generator.load_seconds:.2f} s; image {record['image_seconds']:.2f} s"
        )
