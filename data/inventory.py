"""Index Kermany-style split/class folders. Explicitly leave unknown identities blank."""

import argparse
from pathlib import Path
from common import write_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    rows = []
    for file in sorted(a.root.rglob("*")):
        if file.suffix.lower() not in {
            ".jpg",
            ".jpeg",
            ".png",
            ".dcm",
            ".dicom",
        } or file.name.startswith("."):
            continue
        label, split = file.parent.name.upper(), file.parent.parent.name.lower()
        if (
            label in {"NORMAL", "PNEUMONIA"}
            and split in {"train", "val", "test"}
            and "__MACOSX" not in file.parts
        ):
            rows.append(
                dict(
                    path=file.relative_to(a.root).as_posix(),
                    patient_id="",
                    study_id="",
                    label=label,
                    view="UNKNOWN",
                    split=split,
                    site="",
                )
            )
    if not rows:
        raise ValueError("Expected split/class/image folders")
    write_rows(a.output, rows)
    print(
        f"Indexed {len(rows)} images. Fill patient_id from a verified mapping before preparation."
    )


if __name__ == "__main__":
    main()
