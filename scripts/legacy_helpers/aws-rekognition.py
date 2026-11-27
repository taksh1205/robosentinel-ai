# -*- coding: utf-8 -*-
"""
Created on Fri Feb 21 14:59:41 2025

@author: kalpi
"""
import boto3
import os
import json

# AWS Rekognition client
client = boto3.client('rekognition', region_name='us-west-2', 
                      aws_access_key_id='id',
                      aws_secret_access_key='key')

# Input folder containing images
image_folder = "C:/RESEARCH_DATA_NOT_INCLUDED"

# Output folder for JSON responses
output_folder = "C:/RESEARCH_DATA_NOT_INCLUDED"

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

def label_detection(photo_path):
    """
    Sends image to AWS Rekognition for label detection and returns the response.
    """
    with open(photo_path, 'rb') as image:
        response = client.detect_labels(Image={'Bytes': image.read()}, MaxLabels=20)
    return response

def process_images(image_folder):
    """
    Processes each image in the folder, runs Rekognition, and saves results.
    """
    for filename in os.listdir(image_folder):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):  # Process only image files
            image_path = os.path.join(image_folder, filename)
            print(f"Processing {filename}...")

            # Run AWS Rekognition on the image
            response = label_detection(image_path)

            # Save response as JSON with the same filename
            json_filename = os.path.splitext(filename)[0] + ".json"
            json_path = os.path.join(output_folder, json_filename)

            with open(json_path, 'w') as json_file:
                json.dump(response, json_file, indent=4)

# Process all images in the folder
process_images(image_folder)

print("Processing complete. JSON files saved in:", output_folder)
