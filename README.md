# 🚗 AcciSense — Real-Time Accident Risk Detection System

> A machine learning-powered web application that predicts driving accident risk in real time using sensor data, and assists with safe route planning via an interactive map.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-Web%20Framework-black?logo=flask)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-orange?logo=scikit-learn)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📌 Overview

AcciSense analyses real-time driving sensor inputs — speed, braking force, steering angle, road condition, traffic density, visibility, and tyre health — and classifies the current driving environment as **SAFE**, **MEDIUM**, or **HIGH** risk. An interactive map overlay powered by the OpenRouteService API helps navigate safer routes.

---

## 📁 Project Structure

```
AcciSense/
├── static/
│   ├── alarm.mp3               # Audio alert for HIGH risk events
│   └── pink_car.png            # Map vehicle icon
├── templates/
│   └── index.html              # Single-page frontend (Leaflet map + gauge UI)
├── app.py                      # Flask backend & prediction API
├── data_generation .py         # Synthetic dataset generator
├── detect_outliers.py          # IQR-based outlier detection
├── feature_importance.py       # Feature importance visualiser
├── model_compare.py            # Random Forest vs XGBoost comparison
├── rf_model_train.py           # Standalone Random Forest training script
├── train_accisense_model.py    # Primary training pipeline (used by app)
├── accisense_model.pkl         # Trained Random Forest model (binary)
├── label_encoder.pkl           # Label encoder for SAFE / MEDIUM / HIGH
├── accisense_dataset.csv       # Generated synthetic driving dataset
├── accident_top_features.png   # Feature importance bar chart
├── requirements.txt            # Pinned Python dependencies
└── .env                        # API keys — not committed to version control
```

---

## ⚙️ How It Works

### 1. Synthetic Data Generation
15,000 driving records are generated using realistic statistical distributions:

| Feature      | Distribution                    | Range              |
|--------------|---------------------------------|--------------------|
| `speed`      | Normal (μ=80, σ=20)             | 0 – 160 km/h       |
| `brake`      | Exponential (scale=20)          | 0 – 100            |
| `steering`   | Normal (μ=0, σ=10)              | −45° to 45°        |
| `road`       | Uniform integer                 | 0=Dry, 1=Wet       |
| `traffic`    | Uniform integer                 | 0=Low/1=Med/2=High |
| `visibility` | Normal (μ=80, σ=15)             | 10 – 100 %         |
| `tyre`       | Uniform integer                 | 0=Good, 1=Worn     |

### 2. Feature Engineering
Three derived features are computed before training and inference:

```
speed_brake_ratio  = speed / (brake + 1)
steering_intensity = |steering|
visibility_risk    = 100 − visibility
```

### 3. Risk Labelling
A heuristic scoring system assigns training labels:

```
score += speed > 90  → +1.5  |  speed > 110 → +2.0  |  speed > 130 → +2.0
score += brake > 50  → +1.0  |  brake > 70  → +1.5
score += steering_intensity > 15 → +1.0  |  > 25 → +1.5
score += wet road    → +1.5
score += traffic medium → +1.0  |  high → +2.0
score += visibility < 60 → +1.0  |  < 40 → +1.5
score += worn tyre   → +2.0

SAFE   : score < 3.0
MEDIUM : 3.0 ≤ score < 6.5
HIGH   : score ≥ 6.5
```

### 4. Model Training
A **Random Forest** classifier is trained on all 10 features (7 raw + 3 engineered):

- **Estimators:** 200 trees
- **Max depth:** 10
- **Class weight:** `balanced` (handles class imbalance)
- **Random state:** 42 (reproducible)
- **Parallelism:** `n_jobs=-1` (all CPU cores)

### 5. Prediction API
The Flask `/predict` endpoint computes a **piecewise risk probability** (0–100 %) that always falls within the gauge zone matching the predicted risk label.

### 6. Route Planning
The `/get-route` endpoint proxies requests to the **OpenRouteService Directions API** and returns a GeoJSON route rendered on a Leaflet.js map.

---

## 🏷️ Risk Classification

| Label      | Score Range  | Gauge Zone   | Meaning                          |
|------------|--------------|--------------|----------------------------------|
| **SAFE**   | 0 – 2.9      | 0 – 32.9 %   | Normal driving conditions        |
| **MEDIUM** | 3.0 – 6.4    | 33 – 65.9 %  | Elevated risk — drive carefully  |
| **HIGH**   | 6.5+         | 66 – 100 %   | Dangerous — reduce speed         |

Risk gauge mapping formula:

```
SAFE   → risk_pct = min(32.9, (raw_score / 2.0) × 33.0)
MEDIUM → t = (raw_score − 2.0) / 2.0;  risk_pct = 33.0 + t × 33.0
HIGH   → t = (raw_score − 4.0) / 3.8;  risk_pct = 66.0 + t × 34.0
```

---

## 📊 Feature Importance

Top features ranked by the trained Random Forest (approximate values):

| Rank | Feature              | Importance |
|------|----------------------|------------|
| 1    | `traffic`            | ~0.31      |
| 2    | `road`               | ~0.25      |
| 3    | `tyre`               | ~0.17      |
| 4    | `brake`              | ~0.06      |
| 5    | `steering_intensity` | ~0.05      |

See `accident_top_features.png` for the full visual chart.

---

## 🚀 Getting Started

### Prerequisites

- Python **3.10+**
- An [OpenRouteService API key](https://openrouteservice.org/) (free tier available)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/accisense.git
cd accisense

# 2. Create and activate a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Environment Variables

Create a `.env` file in the project root:

```env
ORS_API_KEY=your_openrouteservice_api_key_here
```

> ⚠️ Never commit your `.env` file — it is already listed in `.gitignore`.

### Train the Model

```bash
python train_accisense_model.py
```

This generates `accisense_model.pkl` and `label_encoder.pkl` in the project root.

> Pre-trained model files are included in the repository so this step is optional.

### Run the App

```bash
python app.py
```

Open your browser at **`http://127.0.0.1:5000`**.

---

## 🔌 API Reference

### `POST /predict`

Predict accident risk from live sensor values.

**Request body:**
```json
{
  "speed": 95,
  "brake": 30,
  "steering": -12,
  "road": 1,
  "traffic": 2,
  "visibility": 55,
  "tyre": 0
}
```

| Field        | Type  | Description                                     |
|--------------|-------|-------------------------------------------------|
| `speed`      | float | Vehicle speed in km/h (0 – 160)                 |
| `brake`      | float | Brake pressure percentage (0 – 100)             |
| `steering`   | float | Steering angle in degrees (−45 to 45)           |
| `road`       | int   | Road condition: `0`=Dry, `1`=Wet                |
| `traffic`    | int   | Traffic density: `0`=Low, `1`=Medium, `2`=High  |
| `visibility` | float | Visibility percentage (10 – 100)                |
| `tyre`       | int   | Tyre condition: `0`=Good, `1`=Worn              |

**Response:**
```json
{
  "risk": "HIGH",
  "risk_probability": 78.4,
  "speed": 95.0,
  "brake": 30.0,
  "steering": -12.0,
  "road": 1,
  "traffic": 2,
  "visibility": 55.0,
  "tyre": 0,
  "top_conditions": [
    { "name": "Traffic",  "pct": 20.5, "raw": "High"    },
    { "name": "Road",     "pct": 15.4, "raw": "Wet"     },
    { "name": "Speed",    "pct": 8.7,  "raw": "95 km/h" }
  ]
}
```

---

### `POST /get-route`

Retrieve a driving route via the OpenRouteService API.

**Request body:**
```json
{
  "start_lat": 28.6139,
  "start_lng": 77.2090,
  "end_lat": 28.7041,
  "end_lng": 77.1025
}
```

**Response:** GeoJSON route object from the OpenRouteService Directions API, rendered on the Leaflet map in the frontend.

---

## 🛠️ Utility Scripts

| Script                     | Purpose                                                  |
|----------------------------|----------------------------------------------------------|
| `data_generation .py`      | Generate 15,000 synthetic driving records                |
| `detect_outliers.py`       | IQR-based outlier detection on numeric features          |
| `feature_importance.py`    | Plot and save feature importances from the trained model |
| `model_compare.py`         | Benchmark Random Forest vs XGBoost (accuracy & F1)       |
| `rf_model_train.py`        | Standalone Random Forest training with evaluation metrics |
| `train_accisense_model.py` | Primary training pipeline used by the production app     |

---

## 📦 Dependencies

| Library         | Purpose                                       |
|-----------------|-----------------------------------------------|
| `Flask`         | Web framework & REST API                      |
| `scikit-learn`  | Random Forest classifier & label encoding     |
| `xgboost`       | Model comparison baseline                     |
| `numpy`         | Numerical computation & feature engineering   |
| `pandas`        | Data handling and CSV operations              |
| `joblib`        | Model serialisation (`.pkl` files)            |
| `matplotlib`    | Feature importance visualisation              |
| `requests`      | OpenRouteService API calls                    |
| `python-dotenv` | `.env` file management                        |
| `urllib3`       | HTTP utilities (SSL warning suppression)      |

See [`requirements.txt`](requirements.txt) for full pinned versions.

---

## 🗺️ Frontend Features

The single-page UI (`templates/index.html`) includes:

- **Live Sensor Input Panel** — sliders and dropdowns for all 7 input features
- **Animated Risk Gauge** — colour-coded needle spanning SAFE / MEDIUM / HIGH zones
- **Top 3 Contributing Factors** — percentage breakdown of the biggest risk drivers
- **Leaflet.js Interactive Map** — real-time route visualisation with a custom car icon
- **Audio Alert** — plays `alarm.mp3` automatically when risk reaches HIGH
- **Responsive Design** — works on desktop and mobile browsers

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 📁 Project Structure

```
AcciSense/
├── static/
│   ├── alarm.mp3
│   └── pink_car.png
├── templates/
│   └── index.html
├── app.py                    # Flask backend & prediction API
├── data_generation_.py       # Synthetic dataset generator
├── detect_outliers.py        # IQR-based outlier detection
├── feature_importance.py     # Feature importance visualizer
├── model_compare.py          # Random Forest vs XGBoost comparison
├── rf_model_train.py         # Random Forest training script
├── train_accisense_model.py  # Alternate training pipeline
├── accisense_model.pkl       # Trained Random Forest model
├── label_encoder.pkl         # Label encoder for risk classes
├── accisense_dataset.csv     # Generated synthetic dataset
├── accident_top_features.png # Feature importance chart
├── requirements.txt          # Python dependencies
└── .env                      # API keys (not committed)
```

---

## ⚙️ How It Works

1. **Data Generation** — 15,000 synthetic driving records are created using realistic distributions for speed, braking, steering, road condition, traffic, visibility, and tyre condition.
2. **Feature Engineering** — Three derived features are computed:
   - `speed_brake_ratio` = speed / (brake + 1)
   - `steering_intensity` = |steering|
   - `visibility_risk` = 100 − visibility
3. **Model Training** — A Random Forest classifier (200 estimators, max depth 10) is trained on the engineered features. Risk labels are assigned based on a weighted scoring formula.
4. **Prediction API** — The Flask app exposes a `/predict` endpoint that returns the risk class, a gauge-mapped risk probability (0–100%), and the top 3 contributing factors.
5. **Route Planning** — The `/get-route` endpoint calls the OpenRouteService API to retrieve driving directions between two coordinates.

---

## 🏷️ Risk Classification

| Label  | Risk Score Range | Gauge Zone  |
|--------|-----------------|-------------|
| SAFE   | 0 – 2.0         | 0 – 32.9%   |
| MEDIUM | 2.0 – 4.0       | 33 – 65.9%  |
| HIGH   | 4.0 – 7.8       | 66 – 100%   |

Risk score formula:

```
score = speed/140 + brake/100 + |steering|/40
      + road×1.2 + traffic×0.8 + (100−visibility)/100 + tyre×1.0
```

---

## 📊 Feature Importance

Top features ranked by the trained Random Forest model:

| Rank | Feature           | Importance |
|------|-------------------|------------|
| 1    | traffic           | ~0.31      |
| 2    | road              | ~0.25      |
| 3    | tyre              | ~0.17      |
| 4    | brake             | ~0.06      |
| 5    | steering_intensity| ~0.05      |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- An [OpenRouteService API key](https://openrouteservice.org/)

### Installation

```bash
# Clone the repository
git clone https://github.com/your-username/accisense.git
cd accisense

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

### Environment Variables

Create a `.env` file in the project root:

```env
ORS_API_KEY=your_openrouteservice_api_key_here
```

### Train the Model

```bash
python train_accisense_model.py
```

This generates `accisense_model.pkl` and `label_encoder.pkl`.

### Run the App

```bash
python app.py
```

Then open your browser at `http://127.0.0.1:5000`.

---

## 🔌 API Endpoints

### `POST /predict`

Predict accident risk from driving sensor values.

**Request body:**
```json
{
  "speed": 95,
  "brake": 30,
  "steering": -12,
  "road": 1,
  "traffic": 2,
  "visibility": 55,
  "tyre": 0
}
```

**Response:**
```json
{
  "risk": "HIGH",
  "risk_probability": 78.4,
  "top_conditions": [
    { "name": "Traffic", "pct": 20.5, "raw": "High" },
    { "name": "Road",    "pct": 15.4, "raw": "Wet"  },
    { "name": "Speed",   "pct": 8.7,  "raw": "95 km/h" }
  ]
}
```

### `POST /get-route`

Retrieve a driving route via OpenRouteService.

**Request body:**
```json
{
  "start_lat": 3.1390,
  "start_lng": 101.6869,
  "end_lat": 3.2000,
  "end_lng": 101.7000
}
```

---

## 🛠️ Utility Scripts

| Script                  | Purpose                                              |
|-------------------------|------------------------------------------------------|
| `data_generation_.py`   | Generate 15,000 synthetic driving records            |
| `detect_outliers.py`    | IQR-based outlier detection on numeric features      |
| `feature_importance.py` | Plot feature importance from the trained model       |
| `model_compare.py`      | Compare Random Forest vs XGBoost accuracy and F1     |
| `rf_model_train.py`     | Standalone Random Forest training with evaluation    |

---

## 📦 Dependencies

Key libraries used:

- **Flask** — Web framework
- **scikit-learn** — Random Forest classifier & preprocessing
- **XGBoost** — Model comparison baseline
- **pandas / numpy** — Data handling and feature engineering
- **joblib** — Model serialisation
- **matplotlib** — Feature importance visualisation
- **requests** — OpenRouteService API calls
- **python-dotenv** — Environment variable management

See `requirements.txt` for full pinned versions.

---

## 📄 License

This project is licensed under the MIT License.
