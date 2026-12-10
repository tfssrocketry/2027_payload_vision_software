import tempfile
import unittest
from pathlib import Path

from dataset import SPLITS, validate_dataset, write_dataset_config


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
