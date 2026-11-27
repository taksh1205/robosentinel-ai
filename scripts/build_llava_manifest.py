import os
import csv
import json

base_frames_dir = "/RESEARCH_DATA_NOT_INCLUDED"
features_csv = "/RESEARCH_DATA_NOT_INCLUDED"
output_json = "/RESEARCH_DATA_NOT_INCLUDED"

manifest = []

def build_prompt(row: dict) -> str:
    return (
        "<image>\n"
        "Binary features:\n"
        f"- raining: {row['raining']}\n"
        f"- snow: {row['snow']}\n"
        f"- broken_road: {row['broken_road']}\n"
        f"- curb_present: {row['curb_present']}\n"
        f"- obstacle_present: {row['obstacle_present']}\n"
        f"- on_grass: {row['on_grass']}\n"
        f"- stuck: {row['stuck']}\n\n"
        "Is the robot in an anomaly state?"
    )

def build_response(row: dict) -> str:
    label = int(row["label"])
    notes = row["notes"].strip()

    if label == 1:
        return f"Yes. The robot is in an anomaly state. Context: {notes}."
    return f"No. The robot is not in an anomaly state. Context: {notes}."

with open(features_csv, "r", newline="") as f:
    reader = csv.DictReader(f)

    for row in reader:
        window_id = int(row["window_id"])
        window_folder = os.path.join(base_frames_dir, f"window_{window_id:03d}")

        if not os.path.isdir(window_folder):
            print(f"Warning: missing folder {window_folder}")
            continue

        frame_files = sorted(
            [x for x in os.listdir(window_folder) if x.lower().endswith(".jpg")]
        )

        for frame_file in frame_files:
            frame_path = os.path.join(window_folder, frame_file)

            sample = {
                "id": f"robot_video1_window_{window_id:03d}_{os.path.splitext(frame_file)[0]}",
                "image": frame_path,
                "conversations": [
                    {
                        "from": "human",
                        "value": build_prompt(row)
                    },
                    {
                        "from": "gpt",
                        "value": build_response(row)
                    }
                ]
            }

            manifest.append(sample)

with open(output_json, "w") as f:
    json.dump(manifest, f, indent=2)

print(f"Manifest created with {len(manifest)} samples.")
print(f"Saved to: {output_json}")