# Automatic Traffic Monitoring with Object Counting using YOLO

"A prototype system for automatic traffic monitoring using computer vision technology"

![Detection Example](assets/detection_example.png)

This project detects vehicles in video footage and counts vehicles that cross a defined line to generate traffic statistics. The system uses the YOLO object detection model to identify vehicles and applies a line-crossing logic to record vehicle movement events.

## Overview

Traffic monitoring is essential for analyzing road usage into statistic. Manual traffic counting is time-consuming and prone to error. This project demonstrates a simple automated approach using computer vision.

Each vehicle that cross the defined line is recorded as event and saved into CSV file along with image with timestamp.

The system processes a traffic video and performs:

- Object detection and tracking (vehicle)
- Line-crossing detection
- Traffic statistics and event loggin generation
 
## Sample Output

1. Annotated video

This output contains the processed video with bounding boxes, defined line, and realtime tracking on the object class.
```
    outputs/videos/annotated_VID20250911232632.mp4
```
2. Event screenshot
Screenshots of vehicles that cross the defined line.
```
    outputs/screenshots/event_1_bus_IN_1.2.png
```
![Crossing Example](assets/crossing_example.png)

3. Traffic Logging
Log event of the crossing vehicle stored in CSV file.
```
    outputs/data/traffic_report_VID20250911232632.csv
```

## System Pipeline
```
Video Input:  (video captured from device)
	↓
Yolo Detection:  (YOLO model processing the video)
	↓
Object Tracking:  (each detected object tracked to follow its movement)
	↓
Line Crossing Logic:  (if an object crosses defined line, event to log is triggered)
	↓
Event Logging:  (event is logged as a csv file, screenshot image)
	↓
Annotated Video:  (processed video with bounding boxes, counters, and defined line is saved)
```
![Pipeline](assets/system_pipeline.svg)

## Project Structure
```
    automatic-traffic-monitoring/
    │
    ├── assets/
    ├── experiments/
    ├── models/
    │
    ├── outputs/
    │   ├── data/
    │   │   └── traffic_report_video.csv
    │   │
    │   ├── screenshot/
    │   │   ├── event_1_vehicle_IN_timepstamp.png
    │   │   ├── event_2_vehicle_IN_timepstamp.png
    │   │   │
    │   │   └── ...
    │   │
    │   └── videos/
    │       └── annotated_video.mp4
    │
    ├── videos/
    │   └── video.mp4
    │
    ├── main.py
    ├── README.md
    └── requirements.txt
```
 
## Installation

1. Clone this repository

## How to run
1. Install dependencies
```
    pip install -r requirements.txt
```
2. Run using script
```
    python main.py --video {your target videos} --conf {confidence level} --line_start {start line position} --line_end {end line position}
```
example:
```
    python main.py --video videos/sample_video.mp4 --conf 0.5 --line_start 0 1230 --line_end 1080 1230
```

## Key Highlight
- Vehicle detection using YOLO
- Object tracking across frames
- Configurable counting line position and confidence level
- IN / OUT vehicle counting
- Event logging with timestamps
- Screenshot capture for crossing events
- Annotated output video

## Tech Stack
- Python
- OpenCV
- Ultralitics YOLO
- NumPy
- Pandas
- GoogleColab

## Closing
This project demonstrate a prototype approach how machine learning and AI can help in real world scenario, specially computer vision by combining it with object detection, tracking, and event-logging.

This is but just one of practical application of object detection and exploration of how modern technology can help human manual work.

## Experiment
The experiment folder contains result from earlier poject such as custom trained model, showcasing how this technology can be used outside of traffic monitoring problem.

## Limitations
- Detection accuracy depends on video quality and sensor
- Performance may be limited when running on CPU
- The video on this project capture using mobile phone, which the motion blur and fps reduce detection reliability

## Future Improvement
- Real-time traffic monitoring dashboard
- Multi-lane traffic counting
- Integration with other computer vision device sensor such as CCTV
- Traffic density analysis
- Other video test case other than nightime, upper angle, busy road, etc