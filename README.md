# 🚗 AcciSense — Real-Time Accident Risk Detection System

AcciSense is a machine learning-powered web application that predicts driving accident risk in real time using sensor data. It classifies driving conditions as **SAFE**, **MEDIUM**, or **HIGH** risk and provides an interactive map for safe route planning.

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
