import cv2
import os

video_path = "/RESEARCH_DATA_NOT_INCLUDED"

output_dir = "/RESEARCH_DATA_NOT_INCLUDED"

window_size = 5
fps_extract = 1

os.makedirs(output_dir, exist_ok=True)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

video_fps = cap.get(cv2.CAP_PROP_FPS)
frame_interval = int(video_fps / fps_extract)

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    current_time = frame_count / video_fps
    window_id = int(current_time // window_size)

    window_folder = os.path.join(output_dir, f"window_{window_id:03d}")
    os.makedirs(window_folder, exist_ok=True)

    if frame_count % frame_interval == 0:
        frame_number = int(current_time % window_size)
        frame_name = f"frame_{frame_number:03d}.jpg"
        frame_path = os.path.join(window_folder, frame_name)
        cv2.imwrite(frame_path, frame)

    frame_count += 1

cap.release()
print("Frame extraction complete.")