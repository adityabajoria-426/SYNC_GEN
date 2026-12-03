import copy
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from data.image import standardize
from data.prepare import assign_splits
from evaluation.statistics import frechet, polynomial_mmd
from legacy.extract_project_source import extract


class Integrity(unittest.TestCase):
    def test_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.png"
            Image.fromarray(np.tile(np.arange(80, dtype=np.uint8), (40, 1))).save(path)
            out, meta = standardize(path, 64)
            self.assertEqual((meta["content_width"], meta["content_height"]), (64, 32))
            self.assertTrue((out[:16] == 0).all())

    def test_splits(self):
        rows = [
            dict(patient_id=str(i // 2), study_id="", split="", label=str(i // 2 % 2))
            for i in range(120)
        ]
        original = copy.deepcopy(rows)
        assign_splits(rows, 42)
        assign_splits(original, 42)
        self.assertEqual(rows, original)
        parts = {
            k: {r["patient_id"] for r in rows if r["split"] == k}
            for k in ("train", "val", "test")
        }
        self.assertFalse(parts["train"] & parts["test"])
        rows[0]["split"] = "train"
        rows[1]["split"] = "test"
        with self.assertRaises(ValueError):
            assign_splits(rows, 42)
        rows[0]["patient_id"] = ""
        with self.assertRaises(ValueError):
            assign_splits(rows, 42)

    def test_dicom(self):
        from pydicom.dataset import FileDataset, FileMetaDataset
        from pydicom.uid import (
            ExplicitVRLittleEndian,
            DigitalXRayImageStorageForPresentation,
            generate_uid,
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.dcm"
            meta = FileMetaDataset()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            meta.MediaStorageSOPClassUID = DigitalXRayImageStorageForPresentation
            meta.MediaStorageSOPInstanceUID = generate_uid()
            ds = FileDataset(str(path), {}, file_meta=meta, preamble=bytes(128))
            ds.Modality = "DX"
            ds.PhotometricInterpretation = "MONOCHROME1"
            ds.PresentationLUTShape = "INVERSE"
            ds.SamplesPerPixel = 1
            ds.Rows = 16
            ds.Columns = 16
            ds.BitsAllocated = 16
            ds.BitsStored = 12
            ds.HighBit = 11
            ds.PixelRepresentation = 0
            ds.PixelPaddingValue = 0
            ds.RescaleSlope = 2
            ds.RescaleIntercept = -30
            ds.WindowWidth = 350
            ds.WindowCenter = 120
            ds.ViewPosition = "AP"
            ds.PixelData = np.arange(256, dtype="<u2").reshape(16, 16).tobytes()
            ds.save_as(path, enforce_file_format=True)
            x, info = standardize(path, 16)
            self.assertEqual(x[0, 0], 0)
            self.assertGreater(x[1, 1], x[-1, -1])
            self.assertEqual(info["dicom_view"], "AP")
            ds.NumberOfFrames = 2
            ds.save_as(path, enforce_file_format=True)
            with self.assertRaises(ValueError):
                standardize(path, 16)

    def test_statistics(self):
        rng = np.random.default_rng(7)
        for shape in [(4, 8), (20, 4)]:
            x = rng.normal(size=shape)
            self.assertAlmostEqual(frechet(x, x), 0, places=6)
            self.assertAlmostEqual(frechet(x, x + 1), shape[1], places=6)
        # The archived evaluator symmetrized a noncommuting covariance product.
        from scipy.linalg import sqrtm
        x = np.array([[2, 0], [-2, 0], [0, 1], [0, -1]])
        y = x @ np.array([[1, -1], [1, 1]]) / np.sqrt(2)
        left, right = np.cov(x.T), np.cov(y.T)
        self.assertAlmostEqual(frechet(x, y), np.trace(left + right - 2 * sqrtm(left @ right)))
        x = np.array([[0.0], [1.0]])
        y = np.array([[1.0], [2.0]])
        self.assertAlmostEqual(polynomial_mmd(x, y), (1 + 27) - (1 + 1 + 8 + 27) / 2)

    def test_selective_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "old.zip"
            new = Path(tmp) / "sel.zip"
            with ZipFile(old, "w") as z:
                z.writestr("v3/train.py", "print(1)")
                z.writestr("node_modules/a.js", "old")
                z.writestr("../unsafe.py", "x")
                z.writestr("data/example.dcm", b"ABC")
            _, n = extract(old, new)
            self.assertEqual(n, 1)
            with ZipFile(new) as z:
                self.assertEqual(z.read("legacy/source/v3/train.py"), b"print(1)")
            self.assertTrue(old.exists())


if __name__ == "__main__":
    unittest.main()
