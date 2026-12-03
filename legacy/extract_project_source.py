"""Select source, configuration and small aggregate logs from an existing project ZIP.

Uses only the Python standard library. Run without arguments to choose the input ZIP
on a desktop, or pass INPUT.zip [OUTPUT.zip]. The input is opened read-only.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZIP_DEFLATED

DROP = {
    ".git",
    "node_modules",
    "site-packages",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".cache",
    ".ipynb_checkpoints",
    "dist",
    "build",
    "__macosx",
    "raw",
    "dicom",
    "checkpoints",
    "weights",
    "wandb",
    ".idea",
    "coverage",
}
CODE = {
    ".py",
    ".pyi",
    ".r",
    ".sh",
    ".ps1",
    ".bat",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".css",
    ".html",
}
CONFIG = {".toml", ".yaml", ".yml", ".ini", ".cfg"}
SAFE_JSON = {
    "package.json",
    "config.json",
    "settings.json",
    "params.json",
    "tsconfig.json",
}
MAX_MEMBER = 12 * 1024 * 1024
MAX_TOTAL = 160 * 1024 * 1024


def safe_name(name):
    parts = PurePosixPath(name.replace("\\", "/")).parts
    if not parts or any(p in {"..", "/"} or ":" in p for p in parts):
        return None
    if any(p.lower() in DROP for p in parts) or any(p.startswith(".") for p in parts):
        return None
    return PurePosixPath(*parts)


def category(path):
    name = path.name.lower()
    if re.search(
        r"secret|credential|password|service.account|private.key|token|api.key", name
    ):
        return None
    if path.suffix.lower() in CODE or name == "dockerfile":
        return "source"
    if name.startswith("readme") or name in {
        "requirements.txt",
        "environment.yml",
        "pipfile",
        "setup.cfg",
    }:
        return "documentation"
    if path.suffix.lower() in CONFIG or name in SAFE_JSON:
        return "configuration"
    if path.suffix.lower() == ".ipynb":
        return "notebook"
    if path.suffix.lower() == ".csv" and re.search(
        r"metric|history|loss|curve|comparison|summary|fid|kid", name
    ):
        return "aggregate_csv"
    return None


def small_aggregate(data):
    try:
        first = next(csv.reader(io.StringIO(data.decode("utf-8-sig"))))
    except (UnicodeDecodeError, StopIteration, csv.Error):
        return False
    return not any(
        re.search(
            r"patient|study|filename|path|accession|email|subject|image_id", v, re.I
        )
        for v in first
    )


def extract(source, out):
    source, out = Path(source).resolve(), Path(out).resolve()
    if source == out or out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    kept = []
    total = 0
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "selected.zip"
        with (
            ZipFile(source, "r") as src,
            ZipFile(staged, "w", compression=ZIP_DEFLATED) as dst,
        ):
            seen = set()
            for info in src.infolist():
                if info.is_dir():
                    continue
                path = safe_name(info.filename)
                kind = category(path) if path else None
                counts["files_in_archive"] += 1
                if kind is None or info.file_size > MAX_MEMBER or info.flag_bits & 1:
                    continue
                if total + info.file_size > MAX_TOTAL:
                    raise ValueError(
                        "Source selection exceeds size bound. Review archive tree locally."
                    )
                data = src.read(info)
                if kind == "aggregate_csv" and not small_aggregate(data):
                    continue
                original_sha = hashlib.sha256(data).hexdigest()
                if kind == "notebook":
                    notebook = json.loads(data)
                    for cell in notebook.get("cells", []):
                        if cell.get("cell_type") == "code":
                            cell["outputs"] = []
                            cell["execution_count"] = None
                        cell.pop("attachments", None)
                    notebook.get("metadata", {}).pop("widgets", None)
                    data = (
                        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"
                    ).encode()
                target = "legacy/source/" + path.as_posix()
                if target.casefold() in seen:
                    raise ValueError(f"Conflicting archive entry {path}")
                seen.add(target.casefold())
                dst.writestr(target, data)
                kept.append(
                    dict(
                        path=target,
                        kind=kind,
                        original_sha256=original_sha,
                        archived_sha256=hashlib.sha256(data).hexdigest(),
                    )
                )
                total += len(data)
                counts[kind] += 1
            if not kept:
                raise ValueError(
                    "No eligible code, configs, notebooks or aggregate logs found."
                )
            dst.writestr(
                "selection.json",
                json.dumps(
                    dict(
                        input_name=source.name,
                        input_bytes=source.stat().st_size,
                        counts=dict(counts),
                        files=kept,
                    ),
                    indent=2,
                ),
            )
        # Exclusive output publish, including concurrent runs.
        with staged.open("rb") as src, out.open("xb") as dst:
            try:
                shutil.copyfileobj(src, dst)
            except BaseException:
                dst.close()
                out.unlink(missing_ok=True)
                raise
    return out, len(kept)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", nargs="?")
    p.add_argument("output", nargs="?")
    a = p.parse_args()
    if not a.archive:
        from tkinter import Tk, filedialog

        root = Tk()
        root.withdraw()
        a.archive = filedialog.askopenfilename(
            title="Choose the original project ZIP",
            filetypes=[("ZIP archive", "*.zip")],
        )
        if not a.archive:
            raise SystemExit(0)
    src = Path(a.archive)
    output = a.output or src.with_name(src.stem + "_source.zip")
    saved, n = extract(src, output)
    print(f"Selected {n} files into {saved}")
