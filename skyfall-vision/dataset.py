"""Validate the on-disk YOLO dataset before running Ultralytics."""

import csv
import json
import math
from pathlib import Path


SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
MANIFEST_COLUMNS = ("image", "session", "negative")


def _read_manifest(path, errors):
    entries = {}
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file, strict=True)
            if tuple(reader.fieldnames or ()) != MANIFEST_COLUMNS:
                errors.append(f"{path}: expected header image,session,negative")
                return entries

            for row in reader:
                location = f"{path}:{reader.line_num}"
                if None in row or None in row.values():
                    errors.append(f"{location}: expected exactly three fields")
                    continue
                image, session, negative = (row[key].strip() for key in MANIFEST_COLUMNS)
                parts = image.split("/")
                if (
                    len(parts) != 3
                    or parts[0] != "images"
                    or parts[1] not in SPLITS
                    or "\\" in image
                    or Path(parts[2]).suffix.lower() not in IMAGE_EXTENSIONS
                ):
                    errors.append(f"{location}: expected images/<split>/<filename>")
                    continue
                if not session or negative not in {"0", "1"}:
                    errors.append(f"{location}: session is required and negative must be 0 or 1")
                    continue
                if image in entries:
                    errors.append(f"{location}: duplicate manifest image {image}")
                    continue
                entries[image] = (session, negative == "1")
    except (OSError, UnicodeError, csv.Error) as error:
        errors.append(f"{path}: {error}")
    return entries


def _read_label(path, errors):
    """Return whether the file contains boxes, or None if the file is invalid."""
    try:
        lines = path.read_text(encoding="utf-8").strip().splitlines()
    except (OSError, UnicodeError) as error:
        errors.append(f"{path}: {error}")
        return None

    valid = True
    for number, line in enumerate(lines, 1):
        parts = line.split()
        if len(parts) != 5 or parts[0] != "0":
            errors.append(f"{path}:{number}: expected 0 x_center y_center width height")
            valid = False
            continue
        try:
            x, y, width, height = map(float, parts[1:])
        except ValueError:
            errors.append(f"{path}:{number}: box coordinates must be numbers")
            valid = False
            continue
        epsilon = 1e-6  # Allow rounding at an image edge.
        if not (
            all(math.isfinite(value) and 0 <= value <= 1 for value in (x, y, width, height))
            and width > 0
            and height > 0
            and x - width / 2 >= -epsilon
            and x + width / 2 <= 1 + epsilon
            and y - height / 2 >= -epsilon
            and y + height / 2 <= 1 + epsilon
        ):
            errors.append(f"{path}:{number}: box must have positive size and fit inside the image")
            valid = False
    return bool(lines) if valid else None


def _files(directory, extensions, errors):
    if not directory.is_dir():
        errors.append(f"Missing directory {directory}")
        return []
    files = []
    for path in sorted(directory.iterdir()):
        if path.is_dir():
            errors.append(f"{path}: nested directories are unsupported")
        elif path.is_file() and path.suffix.lower() in extensions:
            files.append(path)
    return files


def validate_dataset(root):
    """Return per-split positive and negative counts and all validation errors."""
    root = Path(root)
    counts = {split: {"positive": 0, "negative": 0} for split in SPLITS}
    errors = []
    entries = _read_manifest(root / "manifest.csv", errors)
    seen_images = set()
    sessions = {}

    for split in SPLITS:
        images = _files(root / "images" / split, IMAGE_EXTENSIONS, errors)
        label_directory = root / "labels" / split
        labels = {path.name for path in _files(label_directory, {".txt"}, errors)}
        stems = set()
        expected_labels = set()
        for image in images:
            stem = image.stem.casefold()
            if stem in stems:
                errors.append(f"{image}: shares a label filename with another image")
            stems.add(stem)

            key = image.relative_to(root).as_posix()
            seen_images.add(key)
            entry = entries.get(key)
            if entry is None:
                errors.append(f"{key}: missing from manifest.csv")
            else:
                session, negative = entry
                first_split = sessions.setdefault(session.casefold(), split)
                if first_split != split:
                    errors.append(f"{key}: session {session!r} appears in both {first_split} and {split}")

            label = label_directory / f"{image.stem}.txt"
            expected_labels.add(label.name)
            if label.name not in labels:
                errors.append(f"{key}: missing label {label.name}")
                continue
            has_boxes = _read_label(label, errors)
            if has_boxes is None or entry is None:
                continue
            if negative == has_boxes:
                expected = "an empty label file" if negative else "at least one rocket box"
                errors.append(f"{key}: manifest negative={int(negative)} requires {expected}")
                continue
            counts[split]["negative" if negative else "positive"] += 1

        for label in sorted(labels - expected_labels):
            errors.append(f"{label_directory / label}: label has no matching image")
        if counts[split]["positive"] == 0:
            errors.append(f"{split}: needs at least one valid image with a rocket box")

    for key in sorted(entries.keys() - seen_images):
        errors.append(f"{key}: manifest entry has no matching image")
    return counts, errors


def write_dataset_config(root):
    """Generate an Ultralytics data YAML using absolute paths."""
    root = Path(root).resolve()
    path = root / ".skyfall-dataset.yaml"
    config = {
        "path": root.as_posix(),
        **{split: f"images/{split}" for split in SPLITS},
        "names": ["rocket"],
    }
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
