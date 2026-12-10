"""Command-line workflow for the Skyfall airframe detector."""

import argparse
import json
import sys
from pathlib import Path

from dataset import validate_dataset, write_dataset_config
from detector import load_detector, predict_image


PRETRAINED_MODEL = "yolo11n.pt"


def _positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _local_file(value):
    path = Path(value).resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"file does not exist: {path}")
    return path


def _model_options(parser):
    parser.add_argument("--imgsz", type=_positive_int, default=640)
    parser.add_argument("--device", default="cpu", help="cpu or a GPU device such as 0")


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="check dataset files, labels, and sessions")
    train = commands.add_parser("train", help="fine-tune YOLO11n using the train and val splits")
    evaluate = commands.add_parser("evaluate", help="evaluate a checkpoint on the test split")
    predict = commands.add_parser("predict", help="write detections and an overlay for one image")
    for command in (validate, train, evaluate):
        command.add_argument("--dataset", type=Path, required=True, help="dataset root")
    for command in (train, evaluate):
        command.add_argument("--runs", type=Path, default=Path("runs"))
    for command in (train, evaluate, predict):
        _model_options(command)
    for command in (evaluate, predict):
        command.add_argument("--checkpoint", type=_local_file, required=True)
    train.add_argument("--epochs", type=_positive_int, default=30)
    train.add_argument("--seed", type=int, default=42)
    predict.add_argument("--image", type=_local_file, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--conf", type=float, default=0.25)
    return parser


def _validate(root):
    counts, errors = validate_dataset(root)
    for split, count in counts.items():
        print(f"{split}: {count['positive']} positive, {count['negative']} negative")
    for error in errors:
        print(error, file=sys.stderr)
    return not errors


def _train(args, config):
    from ultralytics import YOLO

    model = YOLO(PRETRAINED_MODEL, task="detect")
    model.train(
        data=str(config),
        epochs=args.epochs,
        imgsz=args.imgsz,
        device=args.device,
        seed=args.seed,
        workers=0,
        project=str(args.runs.resolve()),
        name="train",
    )
    print(f"Run settings: {model.trainer.save_dir / 'args.yaml'}")
    print(f"Best checkpoint: {model.trainer.best}")


def _evaluate(args, config):
    model = load_detector(args.checkpoint)
    metrics = model.val(
        data=str(config),
        split="test",
        imgsz=args.imgsz,
        device=args.device,
        workers=0,
        project=str(args.runs.resolve()),
        name="test",
        plots=True,
    )
    report = {
        "split": "test",
        "checkpoint": str(args.checkpoint),
        "metrics": {key: float(value) for key, value in metrics.results_dict.items()},
    }
    report_path = metrics.save_dir / "metrics.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Test metrics: {report_path}")


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.command == "predict":
        detections = predict_image(
            load_detector(args.checkpoint),
            args.image,
            imgsz=args.imgsz,
            device=args.device,
            conf=args.conf,
            output=args.output,
        )
        print(f"Wrote {len(detections)} detection(s) to {args.output.resolve()}")
        return 0
    if not _validate(args.dataset):
        return 1
    if args.command == "validate":
        return 0

    config = write_dataset_config(args.dataset)
    # Ultralytics hashes file sizes and paths, so same-size label edits can leave stale caches.
    active_splits = ("train", "val") if args.command == "train" else ("test",)
    for split in active_splits:
        (config.parent / "labels" / f"{split}.cache").unlink(missing_ok=True)
    if args.command == "train":
        _train(args, config)
    else:
        _evaluate(args, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
