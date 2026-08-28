# Automatic Number Plate Recognition

A Python pipeline that detects vehicles and license plates in a video, reads plate text with EasyOCR, interpolates missing tracking frames, and renders an annotated output video.

## Requirements

- Python 3.9 or newer
- A working virtual environment
- The files below, which are not included in this repository:
  - `yolov8n.pt` in the project root (Ultralytics COCO vehicle model)
  - `models/license_plate_detector.pt` (license plate detector)
  - `sample.mp4` (input video)
  - `sort/sort.py` and `sort/__init__.py` (SORT tracker implementation)

## Setup

PowerShell:

```powershell
py -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Place the required model, tracker, and video files in the paths listed above. The detector model must be compatible with the installed Ultralytics version.

## Run

Run commands from the project directory:

```powershell
.\venv\Scripts\python.exe main.py
.\venv\Scripts\python.exe add_missing_data.py
.\venv\Scripts\python.exe visualize.py
```

The stages produce:

1. `test.csv`: detections and recognized plate text.
2. `test_interpolated.csv`: bounding boxes filled between observed frames.
3. `out.mp4`: annotated video with vehicle boxes, plate boxes, and the best OCR result for each tracked vehicle.

## Troubleshooting

- `ModuleNotFoundError`: activate the project virtual environment or run the explicit `venv` Python command above, then reinstall the requirements.
- `SORT tracker is missing`: add the `sort` package files to the project. SORT is a local dependency and is intentionally not fetched automatically.
- `model not found` or `input video not found`: check the required file names and paths.
- EasyOCR may download its language model the first time it runs; internet access may be required for that first run.

## Project files

- `main.py`: detection, tracking, OCR, and CSV generation.
- `util.py`: OCR formatting, plate validation, CSV writing, and vehicle assignment.
- `add_missing_data.py`: interpolation of missing tracked frames.
- `visualize.py`: annotated video generation.
- `requirements.txt`: pinned Python dependencies.
