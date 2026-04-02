# Real-Time Object Detection with YOLO and OpenCV


# Wall Defect Classifier

## Install
pip install -r requirements.txt

## Run
python testing_particular_images.py
## feel free to change the path of the image being tested











## Project Overview
I implemented a real-time object detection pipeline using a pretrained YOLO model and OpenCV. The system captures live webcam frames, runs inference on each frame, and overlays bounding boxes on detected objects.

This project was built incrementally to make debugging easier and to verify that each layer of the system worked before moving to the next stage.

## Tools Used
- Python
- OpenCV
- Ultralytics YOLO
- VS Code
- Virtual environment (`venv`)

## Development Stages

### Stage A: Webcam-Only Test
Tested that the webcam could be accessed correctly through OpenCV and that frames could be displayed in a window.

### Stage B: YOLO-on-Image Test
Verified that the pretrained YOLO model could successfully run inference on a static image and return valid detections.

### Stage C: One Webcam Frame Passed Through YOLO
Captured a single frame from the webcam and passed it through the YOLO model to confirm that live camera input could be processed correctly.

### Stage D: Continuous Webcam Loop with Detections
Built a real-time loop where each webcam frame is processed by YOLO and displayed with live detections.

### Stage E: Bounding-Box Cleanup and Presentation Polish
Improved the display by making bounding boxes, labels, and output presentation cleaner and easier to read.

## Why This Step-by-Step Approach Matters
This staged approach prevents debugging five things at once. By validating one layer at a time, it becomes much easier to isolate errors, confirm progress, and build a stable final system.

## How to Run
1. Activate the virtual environment.
2. Run the Python script.
3. Allow webcam access if prompted.
4. Press the chosen quit key (such as `q`) to exit the live detection window.

## Example Outcome
The final system can detect common objects in real time using a webcam feed and display labeled bounding boxes with confidence scores.

## Future Improvements
- Try larger YOLO models for higher accuracy
- Improve performance tuning for smoother frame rates
- Add support for custom-trained object classes
- Save detected frames or video output



