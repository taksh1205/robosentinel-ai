from ultralytics import YOLO
import cv2
import pandas as pd
from pathlib import Path

# Set video and model path
VIDEO = "/RESEARCH_DATA_NOT_INCLUDED video.mp4"   # or "ML-model.mov"
WEIGHTS = "/RESEARCH_DATA_NOT_INCLUDED"             # Path to your best.pt
OUT_DIR = Path("detections_out") # Folder to save output CSV

# Create the output directory if it doesn't exist
OUT_DIR.mkdir(exist_ok=True)

# Load the pre-trained model
model = YOLO("yolov8n.pt")  # Use a pre-trained YOLOv8 model

# Open video
cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS) or 30  # Default to 30 if not found
frame_idx = 0

# List to store detections
rows = []

# Process video frames
while True:
    ok, frame = cap.read()
    if not ok:
        break  # If no more frames, break the loop

    # Perform object detection
    results = model.predict(frame, verbose=False)
    r = results[0]

    # If objects are detected, store the details
    if r.boxes is not None:
        for b in r.boxes:
            cls_id = int(b.cls.item())  # Class ID
            conf = float(b.conf.item()) # Confidence score
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()] # Bounding box coordinates
            rows.append({
                "frame": frame_idx,
                "time_sec": frame_idx / fps,
                "class_id": cls_id,
                "class_name": model.names.get(cls_id, str(cls_id)),
                "conf": conf,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2
            })

    # Increment frame index
    frame_idx += 1

# Release video capture
cap.release()

# Create a DataFrame and save results to CSV
df = pd.DataFrame(rows)
csv_path = OUT_DIR / "detections.csv"
df.to_csv(csv_path, index=False)

print(f"Detection completed. Output saved to {csv_path}")
