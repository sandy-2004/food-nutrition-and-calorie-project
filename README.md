# 🥗 Food Vision & Nutrition AI

An AI-powered food recognition and comprehensive nutritional analysis system. It utilizes an **EfficientNet-B0** deep neural network fine-tuned on **485 food categories**, an offline dietary database, and live integration with the **LogMeal API v2**.

---

## 📁 Project Structure

```
foodnutrition/
├── food_nutri_resnet18/    # Trained PyTorch checkpoint directory (485 classes, EfficientNet-B0)
│   ├── data.pkl            # Model architecture & class label metadata
│   └── data/               # Model weight tensor partitions
├── app.py                  # Streamlit Web Dashboard (http://localhost:8501)
├── server.py               # Flask REST API & Web UI (http://localhost:5000)
├── check.py                # Standalone CLI inference & LogMeal reporting script
├── batch_predict.py        # Batch inference tool (exports to CSV / JSON)
├── nutrition_db.py         # Offline nutritional facts engine (USDA/standard dietary reference)
├── supported_classes.json  # Searchable list of all 485 recognizable food categories
├── images1.jpg             # Test sample image (Fried Rice)
└── .vscode/
    └── settings.json       # Automatically selects Python 3.12 interpreter
```

---

## 🚀 Running on Localhost

### 1. Interactive Web Dashboard (Streamlit)
To launch the interactive dashboard:
```bash
streamlit run app.py
```
Open **[http://localhost:8501](http://localhost:8501)** in your browser.

**Features:**
- **Input Options:** One-click test with `images1.jpg`, file upload (JPG/PNG/WEBP), or live webcam capture.
- **Dual AI Recognition:** Displays both local EfficientNet-B0 top-5 predictions and live LogMeal recognition.
- **Nutritional Analytics:** Macronutrient cards, interactive Altair donut chart, and complete micronutrient table.
- **LogMeal Live API:** Complete segmentation & nutrition JSON trees with one-click download.
- **Daily Food Diary:** Log meals across Breakfast, Lunch, Dinner, and Snacks with a running daily calorie calculator.

---

### 2. Command-Line CLI Testing (`check.py`)
Run inference on single images from the terminal:

```bash
# 1. Test sample image with local model:
python check.py

# 2. Test any custom food image:
python check.py "path/to/food.jpg"

# 3. Test with live LogMeal API (displays all recognition & nutrition fields):
python check.py "path/to/food.jpg" --token YOUR_LOGMEAL_TOKEN
```

---

### 3. Batch Evaluation Tool (`batch_predict.py`)
Classify an entire directory of food images and export the results:

```bash
# Process all images in a folder and export to CSV:
python batch_predict.py my_photos/ --output results.csv

# Export to JSON:
python batch_predict.py my_photos/ --output results.json --format json
```

---

### 4. Flask REST API & Web Server (`server.py`)
Run the lightweight web application and REST API on port 5000:
```bash
python server.py
```
Open **[http://localhost:5000](http://localhost:5000)**.

**REST API Endpoint:**
```bash
curl -X POST -F "image=@images1.jpg" -F "token=OPTIONAL_LOGMEAL_TOKEN" http://localhost:5000/predict
```

---

## 🌐 LogMeal API Integration

The project communicates with two LogMeal v2 endpoints:
1. `POST /v2/image/segmentation/complete`: Returns `imageId`, `foodFamily`, `foodType`, bounding boxes, and candidate dish names.
2. `POST /v2/nutrition/recipe/nutritionalInfo`: Returns 35+ macro- and micro-nutrients including calories, proteins, carbohydrates, healthy & saturated fats, vitamins, minerals, and per-food-item breakdowns.

You can provide your token via:
- The sidebar input on **[http://localhost:8501](http://localhost:8501)**
- Command-line flag: `--token YOUR_TOKEN`
- Environment variable: `$env:LOGMEAL_API_TOKEN="YOUR_TOKEN"`

*(If no token is supplied, the app automatically falls back to [`nutrition_db.py`](nutrition_db.py) so predictions and nutritional estimates always work offline!)*
