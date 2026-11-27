import cv2
import os

# Absolute base paths
raw_videos_dir = "/RESEARCH_DATA_NOT_INCLUDED"
output_base_dir = "/RESEARCH_DATA_NOT_INCLUDED"

# Videos to process
video_files = [
    "robot_video2.mp4",
    "robot_video3.mp4",
    "robot_video4.mp4",
]

# Settings
window_size = 5      # seconds
fps_extract = 1      # extract 1 frame per second

def extract_video(video_filename: str):
    video_path = os.path.join(raw_videos_dir, video_filename)
    video_name = os.path.splitext(video_filename)[0]
    output_dir = os.path.join(output_base_dir, video_name)

    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Error: Could not open {video_path}")
        return

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        print(f"Error: Could not read FPS for {video_filename}")
        cap.release()
        return

    frame_interval = int(video_fps / fps_extract)
    if frame_interval <= 0:
        frame_interval = 1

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
    print(f"Done: {video_filename} -> {output_dir}")

for video_file in video_files:
    extract_video(video_file)

print("All frame extraction complete.")