# Real-Time Object Detection with Mirage

Real-time, fully offline object detection from a webcam or video file, powered by
**Mirage** — a compact (~22 MB) on-device vision model from Cactus Compute.
Every detected object is labelled, scored and drawn live on the video stream.

![Pipeline](docs/architecture.png)

## Features

- **Fully on-device:** inference runs locally; no internet connection is needed after the first model download.
- **Live labelling:** colour-coded bounding boxes with label and confidence for each object.
- **Any source:** webcam index or a video file.
- **Recording:** save the annotated stream to `.mp4`, or snapshot single frames with a key press.
- **Headless mode:** run without a display (useful on embedded boards).
- **Clean structure:** detection, drawing and the application loop are separate modules.

## Project structure

```
real-time-object-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── main.py            # CLI entry point and main loop
│   ├── detector.py        # Mirage wrapper -> typed Detection objects
│   └── visualization.py   # Boxes, label tags and on-screen HUD
└── docs/
    └── architecture.png   # Pipeline diagram
```

## Requirements

- Python 3.9 or newer
- A webcam, or a video file
- Packages listed in `requirements.txt`: `opencv-python`, `numpy`, `cactus-compute`


## Usage

```bash
# Default webcam
python src/main.py

# A different camera
python src/main.py --source 1

# A video file
python src/main.py --source path/to/video.mp4

# Record the annotated stream without opening a window
python src/main.py --source path/to/video.mp4 --save-video results/out.mp4 --headless
```

### Options

| Option | Default | Description |
| --- | --- | --- |
| `--source` | `0` | Camera index or path to a video file |
| `--conf` | `0.30` | Minimum detection confidence |
| `--max-objects` | `20` | Maximum objects reported per frame |
| `--width`, `--height` | camera default | Requested camera resolution |
| `--save-video` | off | Write the annotated stream to this `.mp4` file |
| `--headless` | off | Do not open a preview window |
| `--max-frames` | off | Stop after N frames |

### Controls

| Key | Action |
| --- | --- |
| `q` | Quit |
| `s` | Save the current annotated frame to `results/` |

## How it works

1. **Capture:** OpenCV reads a frame from the camera or video file.
2. **Pre-process:** the frame is converted from BGR to RGB.
3. **Detect:** Mirage returns the objects it finds, each with a label, a score and a bounding box on a 0–1000 normalised scale.
4. **Parse:** `detector.py` converts boxes to pixel coordinates, clamps them to the frame and drops detections below the confidence threshold.
5. **Draw:** `visualization.py` draws colour-coded boxes, label tags and a small HUD with FPS and object count.
6. **Output:** the frame is shown, recorded, or saved as a snapshot.

## Troubleshooting

- **Camera does not open:** try `--source 1`, and close other apps that may be using the camera.
- **No boxes appear:** lower `--conf`. If it still shows nothing, print the raw model output once; the parser in `src/detector.py` (`_extract_label`, `_extract_boxes`) is the place to adjust if the output layout differs.
- **Windows blocks `libcactus.dll` ("Part of this app has been blocked"):** Smart App Control blocks unsigned DLLs. Turn it off under *Windows Security → App & browser control → Smart App Control settings*, or run the project in WSL or on another machine. Note that on many Windows 11 versions Smart App Control cannot be turned back on without resetting Windows.
- **Low FPS:** use a smaller capture size (`--width 640 --height 480`) and make sure no other heavy programs are running.

## Acknowledgements

- [Mirage](https://huggingface.co/NarsAI/mirage) / [Cactus Compute](https://cactuscompute.com/blog/mirage) for the on-device vision model
- [OpenCV](https://opencv.org/) for video capture and drawing
