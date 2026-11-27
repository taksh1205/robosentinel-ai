import cv2
import os

RAW_VIDEOS_DIR = "/RESEARCH_DATA_NOT_INCLUDED"
OUTPUT_BASE_DIR = "/RESEARCH_DATA_NOT_INCLUDED"

VIDEO_FILES = [
    "robot_video5.mp4",
    "robot_video6.mp4",
    "robot_video7.mp4",
]

WINDOW_SIZE_SECONDS = 5
FPS_EXTRACT = 1  # 1 frame per second


def extract_video(video_filename: str) -> None:
    video_path = os.path.join(RAW_VIDEOS_DIR, video_filename)
    video_name = os.path.splitext(video_filename)[0]
    output_dir = os.path.join(OUTPUT_BASE_DIR, video_name)

    if not os.path.exists(video_path):
        print(f"Missing video: {video_path}")
        return

    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video: {video_path}")
        return

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        print(f"Error: Could not read FPS for {video_filename}")
        cap.release()
        return

    frame_interval = int(video_fps / FPS_EXTRACT)
    if frame_interval <= 0:
        frame_interval = 1

    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        current_time = frame_count / video_fps
        window_id = int(current_time // WINDOW_SIZE_SECONDS)

        window_folder = os.path.join(output_dir, f"window_{window_id:03d}")
        os.makedirs(window_folder, exist_ok=True)

        if frame_count % frame_interval == 0:
            frame_number_in_window = int(current_time % WINDOW_SIZE_SECONDS)
            frame_name = f"frame_{frame_number_in_window:03d}.jpg"
            frame_path = os.path.join(window_folder, frame_name)
            cv2.imwrite(frame_path, frame)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"Done: {video_filename} -> saved {saved_count} frames in {output_dir}")


def main() -> None:
    for video_file in VIDEO_FILES:
        extract_video(video_file)
    print("All frame extraction complete.")


if __name__ == "__main__":
    main()