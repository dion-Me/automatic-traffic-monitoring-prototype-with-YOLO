import cv2
import os
import argparse
import pandas as pd
from ultralytics import YOLO

# ==============================
# ARGUMENTS
# ==============================

parser = argparse.ArgumentParser()

parser.add_argument("--video", required=True, help="path to video")
parser.add_argument("--conf", type=float, default=0.5, help="confidence threshold")
parser.add_argument("--line_start", nargs=2, type=int, required=True, help="line start x y")
parser.add_argument("--line_end", nargs=2, type=int, required=True, help="line end x y")

args = parser.parse_args()

INPUT_VIDEO = args.video
CONF_THRESHOLD = args.conf
LINE_START = tuple(args.line_start)
LINE_END = tuple(args.line_end)

# ==============================
# OUTPUT FOLDERS
# ==============================

os.makedirs("outputs/videos", exist_ok=True)
os.makedirs("outputs/screenshots", exist_ok=True)
os.makedirs("outputs/data", exist_ok=True)

video_name = os.path.splitext(os.path.basename(INPUT_VIDEO))[0]

OUTPUT_VIDEO = f"outputs/videos/annotated_{video_name}.mp4"
OUTPUT_CSV = f"outputs/data/traffic_report_{video_name}.csv"

# ==============================
# LOAD MODEL
# ==============================

model = YOLO("models/yolo26m.pt")

# ==============================
# VIDEO SETUP
# ==============================

cap = cv2.VideoCapture(INPUT_VIDEO)

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {INPUT_VIDEO}")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

if fps == 0:
    fps = 30

print("Resolution:", width, "x", height)
print("FPS:", fps)

writer = cv2.VideoWriter(
    OUTPUT_VIDEO,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

line_y = LINE_START[1]

# ==============================
# STORAGE
# ==============================

track_memory = {}
counts_in = {}
counts_out = {}

events = []
event_id = 1

names = model.names

frame_count = 0

# ==============================
# PROCESS VIDEO
# ==============================

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    frame_count += 1

    results = model.track(frame, conf=CONF_THRESHOLD, persist=True)

    if results[0].boxes.id is None:
        cv2.line(frame, LINE_START, LINE_END, (0,0,255), 3)
        writer.write(frame)
        continue

    boxes = results[0].boxes.xyxy.cpu().numpy()
    classes = results[0].boxes.cls.cpu().numpy()
    ids = results[0].boxes.id.cpu().numpy()

    for box, cls, track_id in zip(boxes, classes, ids):

        class_name = names[int(cls)]

        x1,y1,x2,y2 = box

        cx = int((x1+x2)/2)
        cy = int((y1+y2)/2)

        timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)/1000

        if class_name not in counts_in:
            counts_in[class_name] = 0
            counts_out[class_name] = 0

        if track_id not in track_memory:
            track_memory[track_id] = cy
            continue

        prev_y = track_memory[track_id]

        event = None

        if prev_y < line_y and cy >= line_y:

            counts_in[class_name] += 1
            direction = "IN"

            event = {
                "event_id":event_id,
                "class":class_name,
                "direction":direction,
                "timestamp":round(timestamp,2)
            }

        elif prev_y > line_y and cy <= line_y:

            counts_out[class_name] += 1
            direction = "OUT"

            event = {
                "event_id":event_id,
                "class":class_name,
                "direction":direction,
                "timestamp":round(timestamp,2)
            }

        if event:

            events.append(event)

            screenshot_path = f"outputs/screenshots/event_{event_id}_{class_name}_{direction}_{round(timestamp,2)}.png"

            cv2.imwrite(screenshot_path, frame)

            event_id += 1

        track_memory[track_id] = cy

        label = f"{class_name}-{int(track_id)}"

        cv2.rectangle(frame,(int(x1),int(y1)),(int(x2),int(y2)),(0,255,0),2)

        cv2.putText(frame,label,(int(x1),int(y1)-10),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)

    cv2.line(frame, LINE_START, LINE_END, (0,0,255), 3)

    # ==============================
    # COUNTER OVERLAY
    # ==============================

    y_offset = 40

    cv2.putText(frame, "TRAFFIC COUNTER",
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0,255,255), 2)

    y_offset += 40

    for cls in counts_in:

        text = f"{cls} IN:{counts_in[cls]} OUT:{counts_out[cls]}"

        cv2.putText(frame, text,
                    (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255,255,255), 2)

        y_offset += 30

    writer.write(frame)

cap.release()
writer.release()

print("Frames processed:", frame_count)

# ==============================
# SAVE CSV
# ==============================

with open(OUTPUT_CSV,"w") as f:

    df_events = pd.DataFrame(events)

    df_events.to_csv(f,index=False)

    f.write("\nSUMMARY\n")

    summary = []

    for cls in counts_in:

        summary.append({
            "class":cls,
            "in_count":counts_in[cls],
            "out_count":counts_out[cls],
            "total":counts_in[cls]+counts_out[cls]
        })

    df_summary = pd.DataFrame(summary)

    df_summary.to_csv(f,index=False)

print("Processing finished")
print("CSV saved:",OUTPUT_CSV)
print("Video saved:",OUTPUT_VIDEO)