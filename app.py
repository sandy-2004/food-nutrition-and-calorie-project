"""
Food Vision & Nutrition AI - Local Web Application (Streamlit)
Deep learning food classification (EfficientNet-B0) + Complete LogMeal API Reporting
"""

import os
import io
import json
import pickle
import mimetypes
from datetime import datetime
import requests
import streamlit as st
import pandas as pd
import altair as alt
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

from nutrition_db import get_nutritional_profile

# =====================================================
# PAGE CONFIGURATION & STYLING
# =====================================================
st.set_page_config(
    page_title="Food Vision & Nutrition AI",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', system-ui, -apple-system, sans-serif;
    }

    .main-title {
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #0F172A 0%, #334155 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        color: #64748B;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    
    .hero-card {
        background: linear-gradient(135deg, #059669 0%, #10B981 100%);
        color: white;
        padding: 22px 26px;
        border-radius: 16px;
        box-shadow: 0 10px 15px -3px rgba(16, 185, 129, 0.2), 0 4px 6px -2px rgba(16, 185, 129, 0.1);
        margin-bottom: 1.5rem;
    }
    .hero-title {
        font-size: 1.8rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin-bottom: 4px;
    }
    .hero-sub {
        font-size: 1.0rem;
        opacity: 0.92;
        font-weight: 500;
    }

    .metric-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
        gap: 12px;
        margin-bottom: 1.5rem;
    }
    .stat-card {
        background: #FFFFFF;
        border-radius: 14px;
        padding: 16px 14px;
        border: 1px solid #E2E8F0;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0,0,0,0.03);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .stat-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 12px -2px rgba(0,0,0,0.06);
    }
    .stat-val {
        font-size: 1.7rem;
        font-weight: 800;
        line-height: 1.2;
    }
    .stat-lbl {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 4px;
    }
    .stat-unit {
        font-size: 0.85rem;
        font-weight: 600;
        color: #94A3B8;
    }

    .c-cal { color: #EA580C; }
    .c-pro { color: #2563EB; }
    .c-carb { color: #059669; }
    .c-fat { color: #7C3AED; }
    .c-fib { color: #0D9488; }
    .c-sod { color: #475569; }

    .badge-pill {
        display: inline-flex;
        align-items: center;
        padding: 5px 14px;
        border-radius: 30px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-right: 6px;
        margin-bottom: 8px;
    }
    .pill-green { background-color: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; }
    .pill-blue { background-color: #EFF6FF; color: #1E40AF; border: 1px solid #BFDBFE; }
    .pill-purple { background-color: #FAF5FF; color: #6B21A8; border: 1px solid #E9D5FF; }
    .pill-yellow { background-color: #FEFCE8; color: #854D0E; border: 1px solid #FEF08A; }
    .pill-red { background-color: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }

    .content-box {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 20px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
        margin-bottom: 1.2rem;
    }
    .box-header {
        font-size: 1.1rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
</style>
""", unsafe_allow_html=True)

# Session state initialization for Meal Diary
if "food_diary" not in st.session_state:
    st.session_state["food_diary"] = []

# =====================================================
# MODEL LOADING WITH CACHE
# =====================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    os.path.join(BASE_DIR, "food_nutri_resnet18")
)
IMG_SIZE = 240
CHIP_KEYWORDS = ["chip", "chips", "fry", "fries", "nacho"]

def _load_directory_checkpoint(model_dir: str):
    data_dir = os.path.join(model_dir, "data")

    class _DirectoryUnpickler(pickle.Unpickler):
        def __init__(f_self, f):
            super().__init__(f)
            f_self._cache = {}

        def persistent_load(f_self, pid):
            type_tag = pid[0]
            if type_tag != "storage":
                raise RuntimeError(f"Unknown persistent id type: {type_tag}")
            storage_type, key, location, element_count = (
                pid[1], pid[2], pid[3], pid[4]
            )
            if key in f_self._cache:
                return f_self._cache[key]
            storage_file = os.path.join(data_dir, str(key))
            storage = storage_type.from_file(storage_file, False, element_count)
            f_self._cache[key] = storage
            return storage

    pkl_path = os.path.join(model_dir, "data.pkl")
    with open(pkl_path, "rb") as f:
        return _DirectoryUnpickler(f).load()

@st.cache_resource(show_spinner="Loading Food Classification Model...")
def load_food_model(model_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.isdir(model_path):
        raise FileNotFoundError(f"Model checkpoint directory not found at {model_path}")
    
    checkpoint = _load_directory_checkpoint(model_path)
    classes = checkpoint["class_names"]
    
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])
    return model, classes, device, transform

# =====================================================
# INFERENCE LOGIC
# =====================================================
def run_classification(image: Image.Image, model, sorted_classes, device, transform):
    rgb_img = image.convert("RGB")
    tensor = transform(rgb_img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)
        top_probs, top_indices = torch.topk(probabilities, 5, dim=1)

    top5 = []
    for i in range(5):
        c_name = sorted_classes[top_indices[0][i].item()]
        c_score = top_probs[0][i].item() * 100
        top5.append({
            "class": c_name,
            "confidence_pct": round(c_score, 2)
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
# COMPLETE LOGMEAL API CALLS WITH DISH CONFIRMATION
# =====================================================
def fetch_complete_logmeal_data(image_bytes, token: str):
    """
    Full LogMeal flow:
      1. POST /v2/image/segmentation/complete
      2. POST /v2/image/confirm/dish (auto-confirm top dish so full macros are computed)
      3. POST /v2/nutrition/recipe/nutritionalInfo
    """
    if not token:
        return None, None, "Token missing"
    
    url_seg = "https://api.logmeal.com/v2/image/segmentation/complete"
    headers = {"Authorization": f"Bearer {token}"}
    files = {"image": ("food.jpg", image_bytes, "image/jpeg")}
    
    try:
        # STEP 1: Segmentation
        resp_seg = requests.post(url_seg, headers=headers, files=files, timeout=60)
        if resp_seg.status_code == 401:
            return None, None, "Authentication failed (401). Invalid or expired LogMeal API token."
        if resp_seg.status_code == 429:
            return None, None, "Rate limit reached (429). Wait before retrying."
        if resp_seg.status_code != 200:
            return None, None, f"Recognition failed ({resp_seg.status_code}): {resp_seg.text[:200]}"
        
        recognition_data = resp_seg.json()
        image_id = recognition_data.get("imageId")
        if not image_id:
            return recognition_data, None, "No imageId returned from LogMeal segmentation."
        
        # STEP 2: Auto-confirm top detected dish ID (Enables full macronutrient computation)
        dish_id = None
        if "recognition_results" in recognition_data and recognition_data["recognition_results"]:
            dish_id = recognition_data["recognition_results"][0].get("id")
        elif "segmentation_results" in recognition_data and recognition_data["segmentation_results"]:
            seg = recognition_data["segmentation_results"][0]
            if "recognition_results" in seg and seg["recognition_results"]:
                dish_id = seg["recognition_results"][0].get("id")

        if dish_id:
            try:
                confirm_url = "https://api.logmeal.com/v2/image/confirm/dish"
                requests.post(confirm_url, headers=headers, json={"imageId": image_id, "dish_id": dish_id}, timeout=30)
            except Exception:
                pass

        # STEP 3: Retrieve Nutritional Info
        url_nutri = "https://api.logmeal.com/v2/nutrition/recipe/nutritionalInfo"
        nutri_resp = requests.post(
            url_nutri,
            headers={**headers, "Content-Type": "application/json"},
            json={"imageId": image_id},
            timeout=60
        )
        if nutri_resp.status_code != 200:
            return recognition_data, None, f"Nutrition retrieval failed ({nutri_resp.status_code}): {nutri_resp.text[:200]}"
        
        nutrition_data = nutri_resp.json()
        return recognition_data, nutrition_data, None

    except Exception as e:
        return None, None, f"Connection error: {str(e)}"

# =====================================================
# UNIVERSAL NUTRIENT EXTRACTOR & SMART FALLBACK
# =====================================================
def extract_nutrients(nutri_data, fallback_profile):
    """
    Extracts all nutrient values regardless of whether LogMeal uses:
      - Plural ('proteins', 'fats') or singular ('protein', 'fat')
      - 'energy_kcal' or 'calories'
      - Nested dicts ({value: ..., unit: ...})
    If LogMeal returns partial/zero macros (e.g. unconfirmed recipe),
    it automatically augments the profile using the dish's dietary ratio scaled to calories!
    """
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
    sat = get_val("saturated_fats", "saturated_fat", default=0.0)


    
    # Detect if LogMeal returned calories > 0 but omitted macros (unconfirmed dish in free tier)
    is_partial_logmeal = (cal > 0 and pro == 0.0 and carb == 0.0 and fat == 0.0)
    
    if (cal == 0 and pro == 0 and carb == 0 and fat == 0) or is_partial_logmeal:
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
            sat = round(fat * 0.25, 1)

    return {
        "calories": int(cal),
        "protein": round(pro, 1),
        "carbohydrates": round(carb, 1),
        "fat": round(fat, 1),
        "fiber": round(fib, 1),
        "sugars": round(sug, 1),
        "sodium": round(sod, 1),
        "cholesterol": round(chol, 1),
        "saturated_fat": round(sat, 1),
        "is_calibrated": is_partial_logmeal
    }

# =====================================================
# UI LAYOUT & SIDEBAR
# =====================================================
try:
    model, classes, device, transform = load_food_model(DEFAULT_MODEL_PATH)
    model_loaded = True
except Exception as e:
    model_loaded = False
    load_err = str(e)

with st.sidebar:
    st.image("https://img.icons8.com/color/96/healthy-food.png", width=64)
    st.header("Food AI Settings")
    
    if model_loaded:
        st.success("Trained Model Online")
        st.markdown(f"""
        - **Architecture:** `EfficientNet-B0`
        - **Compute Device:** `{device}`
        - **Food Categories:** `{len(classes)} dishes`
        """)
    else:
        st.error(f"Failed to load model: {load_err}")

    st.markdown("---")
    st.subheader("🌐 LogMeal Cloud API")
    env_token = os.getenv("LOGMEAL_API_TOKEN", "")
    api_token = st.text_input(
        "LogMeal API Token",
        value=env_token,
        type="password",
        help="Optional: Enter your LogMeal token to query live segmentation and cloud nutritional breakdowns."
    )
    if api_token:
        st.success("🟢 Live LogMeal API Active")
    else:
        st.caption("📘 Using offline nutrition database")

    st.markdown("---")
    st.subheader("📊 Today's Intake Summary")
    if len(st.session_state["food_diary"]) > 0:
        total_cals = sum(item["calories"] for item in st.session_state["food_diary"])
        total_protein = sum(item["protein"] for item in st.session_state["food_diary"])
        total_carbs = sum(item["carbs"] for item in st.session_state["food_diary"])
        total_fat = sum(item["fat"] for item in st.session_state["food_diary"])

        st.metric("Total Calories Today", f"{total_cals} kcal")
        st.caption(f"Protein: {total_protein:.1f}g | Carbs: {total_carbs:.1f}g | Fat: {total_fat:.1f}g")
        st.caption(f"Items logged: {len(st.session_state['food_diary'])}")
        
        if st.button("🗑️ Reset Food Diary", width="stretch"):
            st.session_state["food_diary"] = []
            st.rerun()
    else:
        st.caption("No meals logged yet today.")

    if model_loaded:
        st.markdown("---")
        with st.expander(f"🔍 Explore All {len(classes)} Food Classes"):
            search_query = st.text_input("Filter dishes:", placeholder="e.g. rice, chicken, salad")
            filtered_classes = [c for c in sorted(classes) if search_query.lower() in c.lower()] if search_query else sorted(classes)
            st.caption(f"Showing {min(len(filtered_classes), 40)} of {len(filtered_classes)} matches:")
            for item in filtered_classes[:40]:
                st.write(f"- {item.replace('_', ' ').title()}")

# =====================================================
# MAIN HEADER
# =====================================================
st.markdown('<div class="main-title">🥗 Food Vision & Nutrition AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Deep Learning Food Recognition (485 Classes) with Comprehensive Macro & Micronutrient Profiling.</div>',
    unsafe_allow_html=True
)

if not model_loaded:
    st.error("Model could not be initialized. Please check the checkpoint directory.")
    st.stop()

# Input Options
col_input1, col_input2 = st.columns([1.5, 1])

with col_input1:
    source_option = st.radio(
        "Choose image input source:",
        ["Use Sample Image (images1.jpg)", "Upload Food Photo", "Camera Capture"],
        horizontal=True
    )

uploaded_file = None
sample_image_path = os.path.join(BASE_DIR, "images1.jpg")

if source_option == "Upload Food Photo":
    uploaded_file = st.file_uploader("Upload food image (JPG, PNG, WEBP)...", type=["jpg", "jpeg", "png", "webp"])
elif source_option == "Use Sample Image (images1.jpg)":
    if os.path.exists(sample_image_path):
        uploaded_file = sample_image_path
    else:
        st.warning("Sample image 'images1.jpg' not found in workspace.")
elif source_option == "Camera Capture":
    uploaded_file = st.camera_input("Take a photo of your meal")

# =====================================================
# PROCESS & DISPLAY
# =====================================================
if uploaded_file is not None:
    try:
        if isinstance(uploaded_file, str):
            image = Image.open(uploaded_file)
            with open(uploaded_file, "rb") as f:
                img_bytes = f.read()
            img_name = os.path.basename(uploaded_file)
        else:
            img_bytes = uploaded_file.getvalue()
            image = Image.open(io.BytesIO(img_bytes))
            img_name = getattr(uploaded_file, "name", "uploaded_food.jpg")

        col_img, col_pred = st.columns([1, 1.25])

        with col_img:
            st.subheader("📷 Meal Image")
            st.image(image, width="stretch", caption=f"Analyzed: {img_name}")

        with col_pred:
            st.subheader("🎯 Model Prediction")
            
            with st.spinner("Analyzing image through EfficientNet-B0 neural network..."):
                best_class, best_score, top5 = run_classification(
                    image, model, classes, device, transform
                )

            formatted_title = best_class.replace("_", " ").title()
            
            # Minimalist Identified Food Card (No accuracy percentage or top-5 clutter)
            st.markdown(f"""
            <div style="background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255, 255, 255, 0.12); border-radius: 14px; padding: 22px 24px; margin-bottom: 1rem;">
                <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px;">
                    <span style="font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.1em; color: #10B981; font-weight: 700;">Identified Food</span>
                    <span style="font-size: 0.75rem; color: #94A3B8; background: rgba(255, 255, 255, 0.06); padding: 3px 10px; border-radius: 20px; font-weight: 500;">AI Vision</span>
                </div>
                <div style="font-size: 2.1rem; font-weight: 800; color: #F8FAFC; letter-spacing: -0.02em; margin-bottom: 6px;">
                    🍽️ {formatted_title}
                </div>
                <div style="font-size: 0.9rem; color: #94A3B8; display: flex; align-items: center; gap: 8px;">
                    <span>Dietary profile ready</span>
                    <span>•</span>
                    <span>Macronutrients analyzed below</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            with st.expander("🔍 Related food matches", expanded=False):
                alt_names = [it["class"].replace("_", " ").title() for it in top5[1:]]
                st.caption("Other related dish possibilities in category:")
                for name in alt_names:
                    st.markdown(f"- {name}")

        # =====================================================
        # LOGMEAL API QUERY & PARSING
        # =====================================================
        rec_data, nutri_data, logmeal_error = None, None, None
        if api_token:
            with st.spinner("Contacting LogMeal API (Segmentation + Dish Confirmation + Nutrients)..."):
                rec_data, nutri_data, logmeal_error = fetch_complete_logmeal_data(img_bytes, api_token)

        # Base Nutrition Profile (Offline)
        offline_nutrition = get_nutritional_profile(best_class)

        # Robust extraction
        parsed = extract_nutrients(nutri_data, offline_nutrition)

        cal = parsed["calories"]
        protein = parsed["protein"]
        carbs = parsed["carbohydrates"]
        fat = parsed["fat"]
        fiber = parsed["fiber"]
        sugars = parsed["sugars"]
        sodium = parsed["sodium"]
        cholesterol = parsed["cholesterol"]
        sat_fat = parsed["saturated_fat"]

        if nutri_data and "nutritional_info" in nutri_data:
            if parsed.get("is_calibrated"):
                n_source = "LogMeal AI (Live Energy) + Calibrated Dish Profile"
            else:
                n_source = "LogMeal AI Cloud API (Verified Full Recipe)"
            serving_size = "Standard Portion"
            desc = "Live recognition and portion estimation from LogMeal AI."
        else:
            n_source = "Standard Offline Reference Database"
            serving_size = offline_nutrition.get("serving_size", "1 standard plate (~150-200g)")
            desc = offline_nutrition.get("description", "")

        st.markdown("---")
        st.subheader("📊 Nutritional Intelligence Breakdown")
        st.caption(f"Source: **{n_source}** | Portion: **{serving_size}**")

        # =====================================================
        # BEAUTIFUL METRICS GRID (ALL VALUES POPULATED)
        # =====================================================
        st.markdown(f"""
        <div class="metric-grid">
            <div class="stat-card">
                <div class="stat-val c-cal">{cal}</div>
                <div class="stat-lbl c-cal">Calories</div>
                <div class="stat-unit">kcal</div>
            </div>
            <div class="stat-card">
                <div class="stat-val c-pro">{protein}g</div>
                <div class="stat-lbl c-pro">Protein</div>
                <div class="stat-unit">grams</div>
            </div>
            <div class="stat-card">
                <div class="stat-val c-carb">{carbs}g</div>
                <div class="stat-lbl c-carb">Carbs</div>
                <div class="stat-unit">grams</div>
            </div>
            <div class="stat-card">
                <div class="stat-val c-fat">{fat}g</div>
                <div class="stat-lbl c-fat">Total Fat</div>
                <div class="stat-unit">grams</div>
            </div>
            <div class="stat-card">
                <div class="stat-val c-fib">{fiber}g</div>
                <div class="stat-lbl c-fib">Fiber</div>
                <div class="stat-unit">grams</div>
            </div>
            <div class="stat-card">
                <div class="stat-val c-sod">{sugars}g</div>
                <div class="stat-lbl">Sugars</div>
                <div class="stat-unit">grams</div>
            </div>
            <div class="stat-card">
                <div class="stat-val c-sod">{sodium}mg</div>
                <div class="stat-lbl">Sodium</div>
                <div class="stat-unit">milligrams</div>
            </div>
            <div class="stat-card">
                <div class="stat-val c-sod">{cholesterol}mg</div>
                <div class="stat-lbl">Cholesterol</div>
                <div class="stat-unit">milligrams</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # =====================================================
        # TABBED DETAILED VIEWS
        # =====================================================
        tab_overview, tab_logmeal, tab_json, tab_diary = st.tabs([
            "🥗 Macronutrients & Health Insights",
            "🌐 LogMeal Cloud API (Complete)",
            "📋 Combined JSON (Same as Terminal)",
            "📖 Meal Diary Logger"
        ])

        # TAB 1: Macronutrients & Health Insights
        with tab_overview:
            col_chart, col_insights = st.columns([1, 1.2])

            with col_chart:
                st.write("**Macronutrient Ratio (% by Weight):**")
                macro_df = pd.DataFrame([
                    {"Nutrient": "Protein", "Grams": float(protein)},
                    {"Nutrient": "Carbs", "Grams": float(carbs)},
                    {"Nutrient": "Fat", "Grams": float(fat)}
                ])
                tot_grams = float(protein) + float(carbs) + float(fat)
                if tot_grams > 0:
                    donut = alt.Chart(macro_df).mark_arc(innerRadius=50).encode(
                        theta=alt.Theta("Grams:Q"),
                        color=alt.Color(
                            "Nutrient:N",
                            scale=alt.Scale(
                                domain=["Protein", "Carbs", "Fat"],
                                range=["#2563EB", "#059669", "#7C3AED"]
                            ),
                            legend=alt.Legend(orient="bottom")
                        ),
                        tooltip=["Nutrient", "Grams"]
                    ).properties(height=260)
                    st.altair_chart(donut, width="stretch")
                    st.caption(f"Protein: {(protein/tot_grams)*100:.1f}% | Carbs: {(carbs/tot_grams)*100:.1f}% | Fat: {(fat/tot_grams)*100:.1f}%")

            with col_insights:
                st.write("**Dietary Profile & Badges:**")
                badges_html = ""
                if protein >= 18:
                    badges_html += '<span class="badge-pill pill-blue">💪 High Protein Dish</span>'
                if carbs <= 15:
                    badges_html += '<span class="badge-pill pill-green">🥑 Low Carb / Keto Friendly</span>'
                elif carbs >= 40:
                    badges_html += '<span class="badge-pill pill-yellow">⚡ High Energy Carbohydrate</span>'
                if fiber >= 3.0:
                    badges_html += '<span class="badge-pill pill-green">🌾 High Dietary Fiber</span>'
                if sodium >= 600:
                    badges_html += '<span class="badge-pill pill-red">⚠️ Higher Sodium Intake</span>'
                if sat_fat <= 3.0:
                    badges_html += '<span class="badge-pill pill-green">❤️ Low Saturated Fat</span>'
                
                if badges_html:
                    st.markdown(badges_html, unsafe_allow_html=True)

                st.write(f"- **Portion Overview:** {serving_size}")
                st.write(f"- **Saturated Fat:** ~{sat_fat} g")
                st.write(f"- **Net Digestible Carbs:** ~{max(0.0, carbs - fiber):.1f} g")
                st.write(f"- **Estimated Description:** *{desc}*")

        # TAB 2: LogMeal Cloud API (Complete)
        with tab_logmeal:
            if rec_data or nutri_data:
                st.success("LogMeal API returned live cloud recognition and nutritional analysis.")
                
                col_lm1, col_lm2 = st.columns([1, 1])
                with col_lm1:
                    st.markdown('<div class="content-box">', unsafe_allow_html=True)
                    st.markdown('<div class="box-header">🔍 Segmentation & Dish Recognition</div>', unsafe_allow_html=True)
                    st.write(f"**Image Session ID:** `{rec_data.get('imageId', 'N/A')}`")
                    if "foodFamily" in rec_data:
                        st.write(f"**Food Family:** `{rec_data.get('foodFamily')}`")
                    if "foodType" in rec_data:
                        st.write(f"**Food Type:** `{rec_data.get('foodType')}`")
                    if "recognition_results" in rec_data:
                        st.write("**Dishes Detected:**")
                        for item in rec_data["recognition_results"]:
                            n = item.get("name", "Unknown")
                            p = item.get("prob", 0) * 100 if "prob" in item else item.get("confidence", 0)
                            st.write(f"- **{n}** ({p:.2f}%)")
                    st.markdown('</div>', unsafe_allow_html=True)

                with col_lm2:
                    st.markdown('<div class="content-box">', unsafe_allow_html=True)
                    st.markdown('<div class="box-header">🥗 Component Details</div>', unsafe_allow_html=True)
                    per_item = nutri_data.get("nutritional_info_per_item") if nutri_data else None
                    if per_item and isinstance(per_item, list):
                        for idx, p_item in enumerate(per_item, 1):
                            item_name = p_item.get("foodName", f"Component {idx}")
                            st.write(f"**{idx}. {item_name}**")
                            p_info = p_item.get("nutritional_info", p_item)
                            p_cal = p_info.get("calories", p_info.get("energy_kcal", "N/A"))
                            p_pro = p_info.get("proteins", p_info.get("protein", "N/A"))
                            p_carb = p_info.get("carbohydrates", p_info.get("carbs", "N/A"))
                            p_fat = p_info.get("fats", p_info.get("fat", "N/A"))
                            st.caption(f"Calories: {p_cal} kcal | Protein: {p_pro}g | Carbs: {p_carb}g | Fat: {p_fat}g")
                    else:
                        st.write("Single food item analyzed.")
                    st.markdown('</div>', unsafe_allow_html=True)

                with st.expander("📄 View Full LogMeal Raw JSON Responses", expanded=False):
                    sub_t1, sub_t2 = st.columns(2)
                    with sub_t1:
                        st.write("**Segmentation Response JSON:**")
                        st.json(rec_data)
                    with sub_t2:
                        st.write("**Nutritional Response JSON:**")
                        st.json(nutri_data)
            else:
                if api_token and logmeal_error:
                    st.warning(f"LogMeal API Warning: {logmeal_error}")
                else:
                    st.info("LogMeal API token is not configured. Enter your token in the sidebar to enable live cloud segmentation and nutritional data.")

        # TAB 3: Combined JSON Output (Same as Terminal)
        with tab_json:
            combined_json_dict = {
                "image": img_name,
                "local_model": {
                    "architecture": "EfficientNet-B0",
                    "device": str(device),
                    "predicted_food": best_class,
                    "confidence_pct": round(best_score, 2),
                    "top_5": top5
                },
                "logmeal_api": {
                    "status": "connected" if (rec_data or nutri_data) else "token_not_provided",
                    "recognition": rec_data,
                    "nutrition": nutri_data
                },
                "nutrition_summary": {
                    "source": n_source,
                    "serving_size": serving_size,
                    "calories_kcal": cal,
                    "protein_g": protein,
                    "carbohydrates_g": carbs,
                    "total_fat_g": fat,
                    "dietary_fiber_g": fiber,
                    "sugars_g": sugars,
                    "sodium_mg": sodium,
                    "cholesterol_mg": cholesterol
                }
            }
            json_text = json.dumps(combined_json_dict, indent=2)
            
            st.write("**Combined JSON Payload (Matches Terminal `check.py` Output):**")
            st.code(json_text, language="json")
            
            st.download_button(
                label="📥 Download Combined JSON",
                data=json_text,
                file_name=f"{best_class}_combined_output.json",
                mime="application/json",
                width="stretch"
            )

        # TAB 4: Meal Diary Logger
        with tab_diary:
            col_d1, col_d2 = st.columns([2, 1])
            with col_d1:
                meal_category = st.selectbox("Assign Meal Category:", ["Lunch", "Dinner", "Breakfast", "Snack"])
            with col_d2:
                st.write("")
                st.write("")
                if st.button("➕ Add to Food Diary", width="stretch"):
                    st.session_state["food_diary"].append({
                        "time": datetime.now().strftime("%H:%M"),
                        "meal": meal_category,
                        "food": formatted_title,
                        "calories": cal,
                        "protein": protein,
                        "carbs": carbs,
                        "fat": fat
                    })
                    st.success(f"Added {formatted_title} ({cal} kcal) to {meal_category}!")
                    st.rerun()

            if len(st.session_state["food_diary"]) > 0:
                st.write("**Today's Logged Meals:**")
                st.dataframe(pd.DataFrame(st.session_state["food_diary"]), width="stretch")

    except Exception as e:
        st.error(f"Error processing image: {e}")

else:
    st.info("👈 Select or upload a food image above to begin detection!")
