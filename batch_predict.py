"""
Batch Food Recognition & Nutrition Export Tool
Classifies multiple images from a folder or file list and exports predictions to CSV/JSON.

Usage:
    python batch_predict.py [directory_or_image_pattern] [--output results.csv]
Examples:
    python batch_predict.py .
    python batch_predict.py images1.jpg
    python batch_predict.py my_food_photos/ --format json
"""

import os
import sys
import glob
import json
import argparse
import pickle
import pandas as pd
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

from nutrition_db import get_nutritional_profile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "food_nutri_resnet18"))
IMG_SIZE = 240
CHIP_KEYWORDS = ["chip", "chips", "fry", "fries", "nacho"]

def load_checkpoint(model_dir: str):
    data_dir = os.path.join(model_dir, "data")
    class _Unpickler(pickle.Unpickler):
        def __init__(self, f):
            super().__init__(f)
            self._cache = {}
        def persistent_load(self, pid):
            type_tag, storage_type, key, loc, count = pid[0], pid[1], pid[2], pid[3], pid[4]
            if key in self._cache: return self._cache[key]
            storage = storage_type.from_file(os.path.join(data_dir, str(key)), False, count)
            self._cache[key] = storage
            return storage

    with open(os.path.join(model_dir, "data.pkl"), "rb") as f:
        return _Unpickler(f).load()

def load_model(model_dir: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = load_checkpoint(model_dir)
    classes = ckpt["class_names"]

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    return model, classes, device, transform

def predict_single_image(image_path: str, model, classes, device, transform):
    try:
        img = Image.open(image_path).convert("RGB")
        tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(tensor)
            probs = torch.softmax(outputs, dim=1)
            top_prob, top_idx = torch.max(probs, dim=1)

        chip_prob = sum(probs[0][i].item() for i, c in enumerate(classes) if any(k in c.lower() for k in CHIP_KEYWORDS))
        
        if chip_prob > top_prob.item():
            food = "potato chips & french fries"
            confidence = chip_prob * 100
        else:
            food = classes[top_idx.item()]
            confidence = top_prob.item() * 100

        nutrition = get_nutritional_profile(food)
        return {
            "file": os.path.basename(image_path),
            "filepath": image_path,
            "predicted_food": food,
            "confidence_pct": round(confidence, 2),
            "calories": nutrition["calories"],
            "protein_g": nutrition["protein"],
            "carbs_g": nutrition["carbohydrates"],
            "fat_g": nutrition["fat"],
            "fiber_g": nutrition["fiber"],
            "serving_size": nutrition["serving_size"],
            "status": "success"
        }
    except Exception as e:
        return {
            "file": os.path.basename(image_path),
            "filepath": image_path,
            "status": f"error: {str(e)}"
        }

def find_images(input_path: str):
    valid_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    images = []

    if os.path.isfile(input_path):
        return [input_path]
    elif os.path.isdir(input_path):
        for root, _, files in os.walk(input_path):
            for file in files:
                if os.path.splitext(file)[1].lower() in valid_extensions:
                    images.append(os.path.join(root, file))
    else:
        # Glob pattern support
        images = [f for f in glob.glob(input_path) if os.path.splitext(f)[1].lower() in valid_extensions]

    return sorted(images)

def main():
    parser = argparse.ArgumentParser(description="Batch Food Recognition & Nutrition Export")
    parser.add_argument("input", nargs="?", default="images1.jpg", help="Image file, folder, or glob pattern")
    parser.add_argument("--output", "-o", default="predictions.csv", help="Output file path (default: predictions.csv)")
    parser.add_argument("--format", choices=["csv", "json"], default="csv", help="Export format (csv or json)")
    args = parser.parse_args()

    images = find_images(args.input)
    if not images:
        print(f"No valid images found for input: '{args.input}'")
        return

    print(f"Found {len(images)} image(s) to process.")
    print("Loading model...")
    model, classes, device, transform = load_model(DEFAULT_MODEL_PATH)
    print(f"Model ready on {device}. Beginning batch inference...\n")

    results = []
    for idx, img_path in enumerate(images, 1):
        res = predict_single_image(img_path, model, classes, device, transform)
        results.append(res)
        if res.get("status") == "success":
            print(f"[{idx}/{len(images)}] {res['file']} -> {res['predicted_food']} ({res['confidence_pct']}%) | {res['calories']} kcal")
        else:
            print(f"[{idx}/{len(images)}] {res['file']} -> {res['status']}")

    df = pd.DataFrame(results)
    if args.format == "csv" or args.output.endswith(".csv"):
        df.to_csv(args.output, index=False)
    else:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    print(f"\nBatch inference complete! Results saved to: {os.path.abspath(args.output)}")

if __name__ == "__main__":
    main()

