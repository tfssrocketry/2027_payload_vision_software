# Skyfall Vision

Skyfall Vision trains a one-class YOLO11n detector for the visible Skyfall airframe in perspective images.

## Windows PowerShell setup

Run these commands from the `skyfall-vision` folder with Python 3.12 installed.

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -m unittest discover -s tests -v
```

## Prepare the photos

```text
data/
├── manifest.csv
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

Put images directly in each split folder. Use a unique filename stem within each split and a matching `.txt` label with the same stem and capitalization. Each box is one line in YOLO format: `0 x_center y_center width height`. Divide horizontal values by the image width and vertical values by the image height. Draw the box around the visible airframe, including partial views. Exclude the tether and canopy. Include at least one labeled positive in every split.

Use the same session ID for all images from a recording session, including frames extracted from different clips in that session. Assign the entire session to one split. Tune on `val` and reserve `test` for the final comparison. Keep real tethered footage for that comparison when it becomes available.

List every image in the UTF-8 manifest using a path relative to `data/` with forward slashes. For a deliberate negative, set `negative` to `1` and create an empty label file. Set it to `0` for a positive and include at least one box.

```csv
image,session,negative
images/train/airframe-001.jpg,bench-session-a,0
images/train/empty-sky-002.jpg,bench-session-a,1
images/val/airframe-101.jpg,bench-session-b,0
images/test/airframe-201.jpg,bench-session-c,0
```

## Validate, train, evaluate, and predict

```powershell
& $python skyfall.py validate --dataset data
& $python skyfall.py train --dataset data --epochs 1 --imgsz 320 --device cpu --seed 42 --runs runs/smoke
& $python skyfall.py train --dataset data --epochs 30 --imgsz 640 --device cpu --seed 42
& $python skyfall.py evaluate --dataset data --checkpoint runs/train/weights/best.pt
& $python skyfall.py predict --checkpoint runs/train/weights/best.pt --image photo.jpg --output runs/predict
```

The first training run downloads pretrained weights. Training uses `train` and `val` and prints the paths to `args.yaml` and `weights/best.pt`. Later runs can use numbered output folders. Use the printed checkpoint path for evaluation and prediction. CPU is the default. Use `--device 0` with a CUDA-enabled PyTorch installation to train or infer on the first GPU. For evaluation and prediction at a different size, pass `--imgsz`.

Evaluation runs on `test` and saves metrics and plots in the test run folder. For a qualitative check, run prediction on held-out partial views and negative frames and inspect the overlays for missed or spurious boxes.

Prediction writes `annotated.png` and `detections.json` to the requested folder. Each detection has a `box_xyxy` array in original-image pixels ordered as left, top, right, bottom, and a `confidence` score. With no detections above the threshold, the JSON is `{"detections": []}`. Set `--conf` to adjust the default threshold of 0.25. Use a different output folder to keep a previous prediction.

To reuse inference, load the checkpoint once with `detector.load_detector(checkpoint)` and pass that model to `detector.predict_image(model, image)`. The function accepts an image path or a BGR NumPy array and returns a detection list. Pass `output=...` to also write the files.

## Files

- `dataset.py` validates image and label pairs, boxes, and split membership, and writes the Ultralytics dataset configuration.
- `detector.py` loads a trained checkpoint, runs prediction, and writes prediction outputs.
- `skyfall.py` exposes validation, training, test evaluation, and prediction commands.
- `requirements.txt` pins the Ultralytics version.
- `tests/test_workflow.py` uses temporary fixtures to verify dataset checks and the prediction output format.
- `.gitignore` keeps local training data, environments, and outputs out of commits.
