import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from dataset import SPLITS, validate_dataset, write_dataset_config
from detector import predict_image
from skyfall import main


class DatasetTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = self.root / "manifest.csv"
        self.rows = ["image,session,negative"]
        for split in SPLITS:
            (self.root / "images" / split).mkdir(parents=True)
            (self.root / "labels" / split).mkdir(parents=True)
            self.add_image(split, "airframe", split, label="0 0.5 0.5 1 1\n")
        self.add_image("test", "sky", "test", label="", negative=1)

    def add_image(self, split, name, session, label, negative=0):
        image = f"images/{split}/{name}.jpg"
        (self.root / image).touch()  # The validator checks the pairs and label contents.
        if label is not None:
            (self.root / "labels" / split / f"{name}.txt").write_text(label, encoding="utf-8")
        self.rows.append(f"{image},{session},{negative}")
        self.manifest.write_text("\n".join(self.rows) + "\n", encoding="utf-8")

    def test_valid_dataset_including_deliberate_negative(self):
        counts, errors = validate_dataset(self.root)
        self.assertEqual(errors, [])
        self.assertEqual(counts["test"], {"positive": 1, "negative": 1})
        config = write_dataset_config(self.root).read_text(encoding="utf-8")
        self.assertIn('"test": "images/test"', config)
        self.assertIn(self.root.resolve().as_posix(), config)

    def test_session_cannot_cross_splits(self):
        self.add_image("val", "another", "TRAIN", label="0 .5 .5 .2 .2")
        _, errors = validate_dataset(self.root)
        self.assertTrue(any("appears in both train and val" in error for error in errors), errors)

    def test_training_discards_train_and_val_label_caches(self):
        caches = {split: self.root / "labels" / f"{split}.cache" for split in SPLITS}
        for cache in caches.values():
            cache.touch()
        with patch("skyfall._train") as train:
            self.assertEqual(main(["train", "--dataset", str(self.root)]), 0)
        train.assert_called_once()
        self.assertFalse(caches["train"].exists())
        self.assertFalse(caches["val"].exists())
        self.assertTrue(caches["test"].exists())

    def test_missing_pairs_and_stale_manifest(self):
        self.add_image("train", "unlabeled", "train", label=None)
        (self.root / "images" / "test" / "sky.jpg").unlink()
        (self.root / "images" / "val" / "unlisted.png").touch()
        _, errors = validate_dataset(self.root)
        for message in (
            "missing label unlabeled.txt",
            "label has no matching image",
            "manifest entry has no matching image",
            "missing from manifest.csv",
        ):
            self.assertTrue(any(message in error for error in errors), errors)

    def test_invalid_boxes_and_negative_mismatches(self):
        self.add_image("train", "wrong-class", "train", label="1 .5 .5 .2 .2")
        self.add_image("train", "out-of-frame", "train", label="0 .95 .5 .2 .2")
        self.add_image("train", "nonfinite", "train", label="0 .5 NaN .2 .2")
        self.add_image("val", "empty-positive", "val", label="")
        self.add_image("test", "boxed-negative", "test", label="0 .5 .5 .2 .2", negative=1)
        self.add_image("test", "unlabeled-negative", "test", label=None, negative=1)
        _, errors = validate_dataset(self.root)
        for message in (
            "expected 0 x_center y_center width height",
            "out-of-frame.txt:1: box must",
            "nonfinite.txt:1: box must",
            "negative=0 requires at least one rocket box",
            "negative=1 requires an empty label file",
            "missing label unlabeled-negative.txt",
        ):
            self.assertTrue(any(message in error for error in errors), errors)


class PredictionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.image = self.root / "frame.jpg"
        self.image.touch()
        self.output = self.root / "prediction"

    def model_with_boxes(self, coordinates, confidences):
        boxes = SimpleNamespace(
            xyxy=Mock(tolist=Mock(return_value=coordinates)),
            conf=Mock(tolist=Mock(return_value=confidences)),
        )
        result = SimpleNamespace(
            boxes=boxes, save=lambda filename: Path(filename).write_bytes(b"annotated")
        )
        return Mock(predict=Mock(return_value=[result]))

    def test_cli_writes_pixel_boxes_and_annotated_image(self):
        model = self.model_with_boxes([[13.5, 20.0, 55.0, 90.25]], [0.8])
        checkpoint = self.root / "best.pt"
        checkpoint.touch()
        with patch("skyfall.load_detector", return_value=model) as load:
            status = main([
                "predict", "--checkpoint", str(checkpoint), "--image", str(self.image),
                "--output", str(self.output), "--conf", "0.4",
            ])
        self.assertEqual(status, 0)
        load.assert_called_once_with(checkpoint.resolve())
        model.predict.assert_called_once_with(
            source=str(self.image.resolve()), imgsz=640, device="cpu", conf=0.4, verbose=False
        )
        self.assertEqual(
            json.loads((self.output / "detections.json").read_text(encoding="utf-8")),
            {"detections": [{"box_xyxy": [13.5, 20.0, 55.0, 90.25], "confidence": 0.8}]},
        )
        self.assertTrue((self.output / "annotated.png").is_file())

    def test_no_boxes_returns_and_writes_empty_list(self):
        model = self.model_with_boxes([], [])
        self.assertEqual(predict_image(model, self.image, output=self.output), [])
        self.assertEqual(
            json.loads((self.output / "detections.json").read_text(encoding="utf-8")),
            {"detections": []},
        )
        self.assertTrue((self.output / "annotated.png").is_file())

    def test_reused_detector_can_predict_without_writing_files(self):
        model = self.model_with_boxes([], [])
        pixels = object()
        self.assertEqual(predict_image(model, pixels), [])
        model.predict.assert_called_once_with(
            source=pixels, imgsz=640, device="cpu", conf=0.25, verbose=False
        )
        self.assertFalse(self.output.exists())
