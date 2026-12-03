"""Display-space chest radiographs. Preserve field of view and source orientation."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def decode(path):
    suffix = Path(path).suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png"}:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            a = np.asarray(im)
            if (
                im.mode == "RGB"
                and np.array_equal(a[..., 0], a[..., 1])
                and np.array_equal(a[..., 1], a[..., 2])
            ):
                a = a[..., 0]
            if a.ndim != 2 or a.dtype not in (np.uint8, np.uint16):
                raise ValueError(
                    f"{path}: expected grayscale or identical RGB channels, 8/16 bit"
                )
            return a, np.ones(a.shape, bool), (1.0, 1.0), False, {}, a.dtype == np.uint8
    if suffix not in {".dcm", ".dicom", ""}:
        raise ValueError(f"Unsupported image format {suffix}")
    import pydicom
    from pydicom.pixels import apply_modality_lut, apply_voi_lut

    ds = pydicom.dcmread(path)
    photo = str(ds.get("PhotometricInterpretation", ""))
    if (
        photo not in {"MONOCHROME1", "MONOCHROME2"}
        or int(ds.get("NumberOfFrames", 1)) != 1
    ):
        raise ValueError("Only single-frame monochrome radiographs supported")
    if (
        ds.get("Modality") not in {"CR", "DX"}
        or ds.get("PresentationIntentType") == "FOR PROCESSING"
    ):
        raise ValueError("Provide display-ready CR/DX radiographs")
    if "PresentationLUTSequence" in ds or getattr(
        ds, "PresentationLUTShape", "IDENTITY"
    ) not in {"IDENTITY", "INVERSE"}:
        raise ValueError(
            "Complex presentation LUT requires site-specific display conversion"
        )
    if "PresentationLUTShape" in ds and (
        (ds.PresentationLUTShape == "INVERSE") != (photo == "MONOCHROME1")
    ):
        raise ValueError("Conflicting presentation polarity needs review")
    raw = ds.pixel_array
    valid = np.ones(raw.shape, bool)
    if "PixelPaddingValue" in ds:
        lo, hi = sorted(
            [
                float(ds.PixelPaddingValue),
                float(ds.get("PixelPaddingRangeLimit", ds.PixelPaddingValue)),
            ]
        )
        valid &= (raw < lo) | (raw > hi)
    display = apply_modality_lut(raw, ds)
    # A VOI LUT indexes integers, while modality rescale may return float values.
    if "VOILUTSequence" in ds and display.dtype.kind == "f":
        if not np.allclose(display, np.rint(display)):
            raise ValueError(
                "Non-integral input to VOI LUT needs site-specific conversion"
            )
        display = np.rint(display).astype(np.int32)
    display = apply_voi_lut(display, ds, index=0)
    spacing = ds.get(
        "PixelSpacing", ds.get("ImagerPixelSpacing", ds.get("PixelAspectRatio", [1, 1]))
    )
    meta = {
        "dicom_view": str(ds.get("ViewPosition", "")).upper(),
        "burned_in": str(ds.get("BurnedInAnnotation", "UNKNOWN")),
        "has_overlay": any(0x6000 <= elem.tag.group <= 0x601E for elem in ds),
    }
    return (
        display,
        valid,
        tuple(map(float, spacing)),
        photo == "MONOCHROME1",
        meta,
        False,
    )


def standardize(path, size):
    display, valid, spacing, inverse, meta, rendered8 = decode(path)
    h, w = display.shape
    valid &= np.isfinite(display)
    if not valid.any() or np.ptp(display[valid].astype(float)) == 0:
        raise ValueError(f"Empty/constant radiograph: {path}")
    if min(spacing) <= 0 or not np.isfinite(spacing).all():
        raise ValueError("Invalid pixel spacing")
    lo, hi = (0, 255) if rendered8 else np.percentile(display[valid], [0.5, 99.5])
    if hi <= lo:
        raise ValueError(f"Insufficient intensity range: {path}")
    arr = np.clip((display.astype(np.float32) - lo) / (hi - lo), 0, 1)
    if inverse:
        arr = 1 - arr
    arr[~valid] = 0
    # A simple source-edge screen. Flags require visual review and can include anatomy.
    margin = max(1, min(w, h) // 12)
    edge = np.ones((h, w), dtype=bool)
    edge[margin:-margin, margin:-margin] = False
    edge_white = float((arr[edge] >= 0.98).mean())
    phys_w, phys_h = w * spacing[1], h * spacing[0]
    scale = size / max(phys_w, phys_h)
    nw, nh = [max(1, round(v * scale)) for v in (phys_w, phys_h)]
    small = Image.fromarray(arr.astype(np.float32)).resize(
        (nw, nh), Image.Resampling.LANCZOS
    )
    out = np.zeros((size, size), dtype=np.uint16)
    y, x = (size - nh) // 2, (size - nw) // 2
    out[y : y + nh, x : x + nw] = np.rint(np.clip(small, 0, 1) * 65535).astype(
        np.uint16
    )
    return out, dict(
        meta,
        width=w,
        height=h,
        content_width=nw,
        content_height=nh,
        edge_white_fraction=round(edge_white, 5),
        pad_fraction=round(1 - nw * nh / size**2, 5),
        p_low=float(lo),
        p_high=float(hi),
    )
