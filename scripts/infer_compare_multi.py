import os
import glob
from PIL import Image
import torch
from transformers import AutoProcessor, AutoModelForCausalLM
from peft import PeftModel
from tqdm import tqdm

# Resolve base paths relative to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

# Config
MODEL_ID = "lmms-lab/LLaVA-OneVision-1.5-4B-Base"
PEFT_CHECKPOINT = os.path.abspath(os.path.join(REPO_ROOT, "..", "outputs", "robot_anomaly_multi_video", "checkpoint-20"))
ROOT = os.path.abspath(os.path.join(REPO_ROOT, "extracted_frames"))
OUT_FILE = os.path.abspath(os.path.join(REPO_ROOT, "outputs", "robot_anomaly_multi_video", "comparison.txt"))
VIDEO_NAMES = ["robot_video2", "robot_video3", "robot_video4"]
MAX_NEW_TOKENS = 20
DO_SAMPLE = False


def collect_images(root, video_names):
    imgs = []
    for v in video_names:
        vdir = os.path.join(root, v)
        if not os.path.isdir(vdir):
            continue
        # find all jpg under windows
        paths = sorted(glob.glob(os.path.join(vdir, "**", "*.jpg"), recursive=True))
        imgs.extend(paths)
    return imgs


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    processor = AutoProcessor.from_pretrained(MODEL_ID, local_files_only=False, trust_remote_code=False)

    # load baseline model
    print("Loading baseline model...")
    baseline = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True)
    baseline.to(device)
    baseline.eval()

    # load FT model (load fresh base then load PEFT adapter)
    print("Loading fine-tuned PEFT model...")
    base_for_ft = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True)
    ft_model = PeftModel.from_pretrained(base_for_ft, PEFT_CHECKPOINT)
    ft_model.to(device)
    ft_model.eval()

    images = collect_images(ROOT, VIDEO_NAMES)
    print(f"Found {len(images)} images")

    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)

    with open(OUT_FILE, "w", encoding="utf-8") as fout:
        for img_path in tqdm(images):
            try:
                img = Image.open(img_path).convert("RGB")
            except Exception as e:
                fout.write(f"{img_path}\nERROR opening image: {e}\n\n")
                continue

            # Simple prompt — include image pad token to mimic training format
            prompt = "<|image_pad|> Is the robot in an anomaly state?"

            inputs = processor(text=[prompt], images=[img], padding=True, return_tensors='pt')

            gen_kwargs = dict(max_new_tokens=MAX_NEW_TOKENS, do_sample=DO_SAMPLE)

            # Prepare inputs for baseline
            inputs_baseline = {}
            for k, v in inputs.items():
                try:
                    inputs_baseline[k] = v.to(device)
                except Exception:
                    pass

            # Generate baseline
            try:
                with torch.no_grad():
                    out_baseline = baseline.generate(**inputs_baseline, **gen_kwargs)
                text_baseline = processor.tokenizer.decode(out_baseline[0], skip_special_tokens=True)
            except Exception as e:
                text_baseline = f"<ERROR during generation: {e}>"

            # Prepare inputs for fine-tuned model (recreate to be safe)
            inputs_ft = {}
            for k, v in inputs.items():
                try:
                    inputs_ft[k] = v.to(device)
                except Exception:
                    pass

            try:
                with torch.no_grad():
                    out_ft = ft_model.generate(**inputs_ft, **gen_kwargs)
                text_ft = processor.tokenizer.decode(out_ft[0], skip_special_tokens=True)
            except Exception as e:
                text_ft = f"<ERROR during generation: {e}>"

            fout.write(f"IMAGE: {img_path}\n")
            fout.write("BASELINE:\n")
            fout.write(text_baseline.strip() + "\n")
            fout.write("FINE-TUNED:\n")
            fout.write(text_ft.strip() + "\n\n")

    print(f"Results written to {OUT_FILE}")


if __name__ == '__main__':
    main()
