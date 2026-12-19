"""Unit tests for dataset extraction, validation, image preprocessing, and binary metrics."""

from __future__ import annotations

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

from preprocessing import extract_dataset, preprocess_uploaded_image, validate_dataset_structure
from train import compute_binary_metrics


def _make_png_bytes(color=(180, 180, 180)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=color).save(buf, format="PNG")
    return buf.getvalue()


class PipelineTests(unittest.TestCase):
    def test_extract_and_validate_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            zip_path = tmp_path / "archive.zip"
            dataset_dir = tmp_path / "BoneFractureDataset"
            img_bytes = _make_png_bytes()

            with zipfile.ZipFile(zip_path, "w") as zf:
                for split in ("training", "testing"):
                    for cls in ("fractured", "not_fractured"):
                        zf.writestr(f"BoneFractureDataset/{split}/{cls}/sample_1.png", img_bytes)
                        zf.writestr(f"BoneFractureDataset/{split}/{cls}/sample_2.png", img_bytes)

            extracted = extract_dataset(zip_path, dataset_dir)
            dist = validate_dataset_structure(extracted)
            self.assertEqual(dist["training"]["fractured"], 2)
            self.assertEqual(dist["training"]["not_fractured"], 2)
            self.assertEqual(dist["testing"]["fractured"], 2)
            self.assertEqual(dist["testing"]["not_fractured"], 2)

    def test_missing_archive_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                extract_dataset(tmp_path / "missing.zip", tmp_path / "BoneFractureDataset")

    def test_invalid_image_rejected(self):
        with self.assertRaises(ValueError):
            preprocess_uploaded_image(b"not-a-valid-image-payload")

    def test_valid_image_preprocessed_to_224_rgb(self):
        batch, rgb = preprocess_uploaded_image(_make_png_bytes())
        self.assertEqual(batch.shape, (1, 224, 224, 3))
        self.assertEqual(rgb.mode, "RGB")

    def test_compute_binary_metrics(self):
        # class 0 = fractured (positive), class 1 = not_fractured (negative)
        y_true = [0, 0, 0, 1, 1, 1]
        y_pred = [0, 0, 1, 0, 1, 1]
        # TP=2, FN=1, FP=1, TN=2 -> acc=4/6, prec=2/3, rec=2/3, f1=2/3
        metrics = compute_binary_metrics(y_true, y_pred)
        self.assertAlmostEqual(metrics["accuracy"], 4 / 6)
        self.assertAlmostEqual(metrics["precision"], 2 / 3)
        self.assertAlmostEqual(metrics["recall"], 2 / 3)
        self.assertAlmostEqual(metrics["f1_score"], 2 / 3)
        self.assertEqual(metrics["confusion_matrix"], [[2, 1], [1, 2]])


if __name__ == "__main__":
    unittest.main()
