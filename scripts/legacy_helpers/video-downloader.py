# -*- coding: utf-8 -*-
"""
Created on Tue Jan 14 12:25:07 2025

@author: kalpi
"""

import pandas as pd
import os
from yt_dlp import YoutubeDL
import requests

# Load Excel file
file_path = 'data.xlsx'

sheet1_df = pd.read_excel(file_path, sheet_name='not working')
sheet2_df = pd.read_excel(file_path, sheet_name='working')

# Create directories for videos
os.makedirs("not_working_videos", exist_ok=True)
os.makedirs("working_videos", exist_ok=True)

def download_video_with_ytdlp(url, save_path, prefix, index):
    file_name = f"{prefix}_{index}.mp4"
    output_path = os.path.join(save_path, file_name)
    ydl_opts = {
        'format': 'best',  # Automatically select the best available format
        'outtmpl': output_path,
        'quiet': False,    # Set to True to suppress logs
    }
    try:
        with YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        print(f"Downloaded video: {file_name}")
    except Exception as e:
        print(f"Error downloading video {url}: {e}")

def download_tiktok_video(url, save_path, prefix, index):
    """Download TikTok video using a TikTok downloader."""
    file_name = f"{prefix}_{index}.mp4"
    output_path = os.path.join(save_path, file_name)
    
    # Replace this with a TikTok downloader API endpoint if available
    api_url = f"https://ttdownloader.com/download?url={url}"
    
    try:
        response = requests.get(api_url, stream=True)
        if response.status_code == 200:
            with open(output_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            print(f"Downloaded TikTok video: {file_name}")
        else:
            print(response)
            print(f"Failed to download TikTok video: {url}")
    except Exception as e:
        print(f"Error downloading TikTok video {url}: {e}")


def download_tiktok_video_with_ytdlp(url, save_path, prefix, index):
    file_name = f"{prefix}_{index}.mp4"
    output_path = os.path.join(save_path, file_name)
    ydl_opts = {
        'format': 'best',
        'outtmpl': output_path,
        'quiet': False,  # Set to True to suppress logs
    }
    try:
        with YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        print(f"Downloaded TikTok video: {file_name}")
    except Exception as e:
        print(f"Error downloading TikTok video {url}: {e}")


def download_video(url, save_path, prefix, index):
    """Determine platform and download video."""
    if "youtube.com" in url or "youtu.be" in url:
        download_video_with_ytdlp(url, save_path, prefix, index)
    elif "tiktok.com" in url:
        download_tiktok_video_with_ytdlp(url, save_path, prefix, index)
    else:
        print(f"Unsupported URL format: {url}")
        

# tiktok_url_test = "https://www.tiktok.com/@soolluxx/video/7360995827319459105"
# yt_url_test = "https://www.youtube.com/shorts/98kUxgmEu58"

# download_video(tiktok_url_test, "test", "tst", 1)
# download_video(yt_url_test, "test", "tst", 2)

# Download videos from "not working" sheet
for idx, row in enumerate(sheet1_df.itertuples(), start=1):
    download_video(row[1], "not_working_videos", "nw", idx)

# Download videos from "working" sheet
for idx, row in enumerate(sheet2_df.itertuples(), start=1):
    download_video(row[1], "working_videos", "w", idx)

print("Video download process completed.")
