import os
import io
import sys
import json
import pickle
import mimetypes
import argparse
import warnings
import requests
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

from nutrition_db import get_nutritional_profile

# Suppress PyTorch storage deprecation warnings for pure JSON stdout
warnings.filterwarnings("ignore")

# =====================================================
# 1. CONFIGURATION
# =====================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "food_nutri_resnet18"))

LOGMEAL_API_TOKEN = os.getenv("LOGMEAL_API_TOKEN")
LOGMEAL_BASE_URL = "https://api.logmeal.com/v2"

IMG_SIZE = 240
CHIP_KEYWORDS = ["chip", "chips", "fry", "fries", "nacho"]


# =====================================================
# 2. LOAD DIRECTORY-FORMAT CHECKPOINT
# =====================================================

def _load_directory_checkpoint(model_dir: str, map_location="cpu") -> dict:
    data_dir = os.path.join(model_dir, "data")

    class _DirectoryUnpickler(pickle.Unpickler):
        def __init__(self, f):
            super().__init__(f)
            self._cache = {}

        def persistent_load(self, pid):
            type_tag = pid[0]
            if type_tag != "storage":
                raise RuntimeError(f"Unknown persistent id type: {type_tag}")
            storage_type, key, location, element_count = pid[1], pid[2], pid[3], pid[4]
            if key in self._cache:
                return self._cache[key]
            storage_file = os.path.join(data_dir, str(key))
            storage = storage_type.from_file(storage_file, False, element_count)
            self._cache[key] = storage
            return storage

    pkl_path = os.path.join(model_dir, "data.pkl")
    with open(pkl_path, "rb") as f:
        return _DirectoryUnpickler(f).load()


# =====================================================
# 3. VALIDATE AND LOAD MODEL
# =====================================================

if not os.path.isdir(MODEL_PATH):
    raise FileNotFoundError(f"Model checkpoint directory not found: {MODEL_PATH}")

checkpoint = _load_directory_checkpoint(MODEL_PATH, map_location=device)
sorted_classes = checkpoint["class_names"]

model = models.efficientnet_b0(weights=None)
num_ftrs = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_ftrs, len(sorted_classes))
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()


# =====================================================
# 4. IMAGE TRANSFORMATIONS
# =====================================================

test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# =====================================================
# 5. FOOD DETECTION USING TRAINED MODEL
# =====================================================

def detect_food(image_path):
    image = Image.open(image_path).convert("RGB")
    input_tensor = test_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        top_probs, top_indices = torch.topk(probabilities, 5, dim=1)

    top5 = []
    for i in range(5):
        class_name = sorted_classes[top_indices[0][i].item()]
        confidence = top_probs[0][i].item() * 100
        top5.append({
            "class": class_name,
            "confidence_pct": round(confidence, 2)
        })

    chip_probability_total = 0.0
    for idx, class_name in enumerate(sorted_classes):
        if any(keyword in class_name.lower() for keyword in CHIP_KEYWORDS):
            chip_probability_total += probabilities[0][idx].item()

    top_prob, top_idx = torch.max(probabilities, dim=1)
    best_raw_class = sorted_classes[top_idx.item()]

    if chip_probability_total > top_prob.item():
        best_class = "potato chips & french fries"
        best_score = chip_probability_total * 100
    else:
        best_class = best_raw_class
        best_score = top_prob.item() * 100

    return best_class, best_score, top5


# =====================================================
# 6. LOGMEAL IMAGE RECOGNITION & DISH CONFIRMATION
# =====================================================

def recognize_with_logmeal(image_path, token):
    url = f"{LOGMEAL_BASE_URL}/image/segmentation/complete"
    headers = {"Authorization": f"Bearer {token}"}

    mime_type, _ = mimetypes.guess_type(image_path)
    if mime_type is None:
        mime_type = "image/jpeg"

    try:
        with open(image_path, "rb") as image_file:
            files = {
                "image": (os.path.basename(image_path), image_file, mime_type)
            }
            response = requests.post(url, headers=headers, files=files, timeout=60)

        if response.status_code != 200:
            return None, {"error": f"HTTP {response.status_code}", "message": response.text[:200]}

        recognition_data = response.json()
        image_id = recognition_data.get("imageId")

        # Auto-confirm top detected dish ID (tells LogMeal which recipe to compute for macros)
        dish_id = None
        if "recognition_results" in recognition_data and recognition_data["recognition_results"]:
            dish_id = recognition_data["recognition_results"][0].get("id")
        elif "segmentation_results" in recognition_data and recognition_data["segmentation_results"]:
            seg = recognition_data["segmentation_results"][0]
            if "recognition_results" in seg and seg["recognition_results"]:
                dish_id = seg["recognition_results"][0].get("id")

        if dish_id and image_id:
            try:
                confirm_url = f"{LOGMEAL_BASE_URL}/image/confirm/dish"
                requests.post(confirm_url, headers=headers, json={"imageId": image_id, "dish_id": dish_id}, timeout=30)
            except Exception:
                pass

        return image_id, recognition_data

    except requests.RequestException as e:
        return None, {"error": "ConnectionError", "message": str(e)}


# =====================================================
# 7. GET NUTRITION INFORMATION FROM LOGMEAL
# =====================================================

def get_nutrition(image_id, token):
    url = f"{LOGMEAL_BASE_URL}/nutrition/recipe/nutritionalInfo"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }
    payload = {"imageId": image_id}

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        if response.status_code != 200:
            return {"error": f"HTTP {response.status_code}", "message": response.text[:200]}
        return response.json()

    except requests.RequestException as e:
        return {"error": "ConnectionError", "message": str(e)}


# =====================================================
# 8. NUTRIENT EXTRACTOR & SMART SCALING
# =====================================================

def _parse_serving_grams(nutri_data, fallback_profile):
    """Read serving_size in grams from LogMeal response or fallback profile."""
    import re
    # LogMeal API: serving_size is a float (grams)
    if isinstance(nutri_data, dict):
        sv = nutri_data.get("serving_size")
        if isinstance(sv, (int, float)) and sv > 0:
            return float(sv)
    # Fallback profile serving_size string e.g. "1 plate (~200g)"
    if fallback_profile:
        sv_str = fallback_profile.get("serving_size", "")
        m = re.search(r"(\d+(?:\.\d+)?)\s*g", sv_str)
        if m:
            return float(m.group(1))
    return 100.0  # already per 100g if unknown


def extract_nutrients(nutri_data, fallback_profile):
    candidates = {}
    if isinstance(nutri_data, dict):
        if "nutritional_info" in nutri_data and isinstance(nutri_data["nutritional_info"], dict):
            candidates = nutri_data["nutritional_info"]
        elif "total_nutritional_info" in nutri_data and isinstance(nutri_data["total_nutritional_info"], dict):
            candidates = nutri_data["total_nutritional_info"]
        elif "nutritional_info_per_item" in nutri_data and isinstance(nutri_data["nutritional_info_per_item"], list) and nutri_data["nutritional_info_per_item"]:
            item = nutri_data["nutritional_info_per_item"][0]
            candidates = item.get("nutritional_info", item)

    def get_val(*keys, default=0.0):
        for k in keys:
            if k in candidates:
                v = candidates[k]
                if isinstance(v, (int, float)):
                    return float(v)
                elif isinstance(v, dict) and "value" in v:
                    try:
                        return float(v["value"])
                    except:
                        pass
                elif isinstance(v, str):
                    try:
                        return float(v.replace("kcal", "").replace("mg", "").replace("g", "").strip())
                    except:
                        pass
        return default

    cal = get_val("calories", "energy_kcal", "energy", default=0.0)
    pro = get_val("proteins", "protein", "total_protein", default=0.0)
    carb = get_val("carbohydrates", "carbs", "carbohydrate", "total_carbohydrates", default=0.0)
    fat = get_val("fats", "fat", "total_fat", default=0.0)
    fib = get_val("fiber", "dietary_fiber", "fibers", default=0.0)
    sug = get_val("sugars", "sugar", default=0.0)
    sod = get_val("sodium", "sodium_mg", default=0.0)
    chol = get_val("cholesterol", "cholesterol_mg", default=0.0)

    # Detect if LogMeal returned calories > 0 but omitted macros (unconfirmed recipe)
    is_partial = (cal > 0 and pro == 0.0 and carb == 0.0 and fat == 0.0)
    if (cal == 0 and pro == 0 and carb == 0 and fat == 0) or is_partial:
        if fallback_profile:
            ref_cal = fallback_profile.get("calories", 250)
            scale = (cal / ref_cal) if (cal > 0 and ref_cal > 0) else 1.0
            if cal == 0:
                cal = ref_cal
            pro = round(fallback_profile.get("protein", 10.0) * scale, 1)
            carb = round(fallback_profile.get("carbohydrates", 35.0) * scale, 1)
            fat = round(fallback_profile.get("fat", 8.0) * scale, 1)
            fib = round(fallback_profile.get("fiber", 2.0) * scale, 1)
            sug = round(fallback_profile.get("sugars", 3.0) * scale, 1)
            sod = round(fallback_profile.get("sodium_mg", 350.0) * scale, 0)
            chol = round(fallback_profile.get("cholesterol_mg", 20.0) * scale, 0)

    return {
        "calories_kcal": round(cal * 100 / serving_g, 1),
        "protein_g": round(pro * 100 / serving_g, 1),
        "carbohydrates_g": round(carb * 100 / serving_g, 1),
        "total_fat_g": round(fat * 100 / serving_g, 1),
        "dietary_fiber_g": round(fib * 100 / serving_g, 1),
        "sugars_g": round(sug * 100 / serving_g, 1),
        "sodium_mg": round(sod * 100 / serving_g, 1),
        "cholesterol_mg": round(chol * 100 / serving_g, 1),
        "is_calibrated": is_partial,
        "serving_grams_used": round(serving_g, 1)
    }


# =====================================================
# 9. MAIN PIPELINE & COMBINED JSON GENERATION
# =====================================================

def predict_food(image_path, token=None) -> str:
    if not os.path.exists(image_path):
        err_json = json.dumps({"error": f"File not found: {image_path}"}, indent=2)
        print(err_json)
        return err_json

    active_token = token or LOGMEAL_API_TOKEN

    # 1. Local Trained Model Inference
    food_name, confidence, top5 = detect_food(image_path)

    # 2. Base Nutrition from Offline Database
    offline_nutrition = get_nutritional_profile(food_name)

    # 3. LogMeal API Query
    logmeal_status = "token_not_provided"
    rec_data = None
    nutri_data = None

    if active_token:
        image_id, rec_data = recognize_with_logmeal(image_path, active_token)
        if image_id:
            logmeal_status = "connected"
            nutri_data = get_nutrition(image_id, active_token)
        else:
            logmeal_status = "recognition_failed"

    # 4. Extract Complete Nutrients
    nutrients = extract_nutrients(nutri_data, offline_nutrition)

    if nutri_data and "nutritional_info" in nutri_data:
        if nutrients.get("is_calibrated"):
            source_lbl = "LogMeal AI (Live Energy) + Calibrated Dish Profile"
        else:
            source_lbl = "LogMeal AI (Verified Full Recipe)"
        serving_lbl = "Standard Portion"
    else:
        source_lbl = "Offline Nutrition Database"
        serving_lbl = offline_nutrition.get("serving_size", "1 standard portion")

    final_nutrition = {
        "source": source_lbl,
        "serving_size": serving_lbl,
        "calories_kcal": nutrients["calories_kcal"],
        "protein_g": nutrients["protein_g"],
        "carbohydrates_g": nutrients["carbohydrates_g"],
        "total_fat_g": nutrients["total_fat_g"],
        "dietary_fiber_g": nutrients["dietary_fiber_g"],
        "sugars_g": nutrients["sugars_g"],
        "sodium_mg": nutrients["sodium_mg"],
        "cholesterol_mg": nutrients["cholesterol_mg"]
    }

    # 5. Build Combined JSON Output Dictionary
    combined_result = {
        "image": os.path.basename(image_path),
        "local_model": {
            "architecture": "EfficientNet-B0",
            "device": str(device),
            "predicted_food": food_name,
            "confidence_pct": round(confidence, 2),
            "top_5": top5
        },
        "logmeal_api": {
            "status": logmeal_status,
            "recognition": rec_data,
            "nutrition": nutri_data
        },
        "nutrition_summary": final_nutrition
    }

    # Format as JSON string
    combined_json_text = json.dumps(combined_result, indent=2)

    # Print directly as text
    print(combined_json_text)

    return combined_json_text


# =====================================================
# 10. CLI EXECUTION
# =====================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Food Detection & Combined JSON Output")
    parser.add_argument("image", nargs="?", default=os.path.join(BASE_DIR, "images1.jpg"), help="Path to image file")
    parser.add_argument("--token", "-t", default=None, help="LogMeal API Token (overrides LOGMEAL_API_TOKEN env var)")
    args = parser.parse_args()

    predict_food(args.image, token=args.token)
