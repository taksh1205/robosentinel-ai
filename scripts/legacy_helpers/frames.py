# -*- coding: utf-8 -*-
"""
Created on Sun Jan 19 16:15:03 2025

@author: kalpi
"""

import cv2
import os
from pathlib import Path

def extract_frames(video_path, output_folder, frame_interval):
    video_name = video_path.stem
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        print(f"Error: Cannot open video file {video_path}")
        return

    frame_rate = cap.get(cv2.CAP_PROP_FPS)
    frame_count = 1
    success, frame = cap.read()
    frame_index = 0

    while success:
        if frame_index % int(frame_rate * frame_interval) == 0:
            frame_name = f"{video_name}_frame_{frame_count}.jpg"
            frame_path = output_folder / frame_name
            cv2.imwrite(str(frame_path), frame)
            frame_count += 1
        
        frame_index += 1
        success, frame = cap.read()

    cap.release()

def main():
    # Input folders
    working_videos_folder = Path("working_videos")
    non_working_videos_folder = Path("not_working_videos")
    
    # Output folder
    output_folder = Path("video_frames_1sec")
    output_folder.mkdir(exist_ok=True)

    # Time interval (in seconds) between frames
    frame_interval = 1

    # Process videos in each folder
    for video_folder in [working_videos_folder, non_working_videos_folder]:
        for video_file in video_folder.glob("*.mp4"):
            extract_frames(video_file, output_folder, frame_interval)

if __name__ == "__main__":
    main()
