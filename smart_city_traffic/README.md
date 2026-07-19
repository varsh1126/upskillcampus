# 🏙️ Smart City Traffic Pattern Forecasting

Forecasting traffic volume at 4 city junctions to help with smart city
infrastructure planning, using SARIMA (statistical) and LSTM (deep
learning) time series models.

**Dataset:** [Smart City Traffic Patterns – Kaggle](https://www.kaggle.com/datasets/utathya/smart-city-traffic-patterns)
- `data/traffic.csv` → training data (Nov 2015 – Jun 2017), columns:
  `DateTime, Junction, Vehicles, ID` (48,120 rows)
- `data/traffic_test_kaggle.csv` → Kaggle's unlabeled test set (optional, for competition submission)

---

## 🚀 Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux

pip install -r requirements.txt
```

---

## ▶️ Run Order

```bash
python 01_eda.py             # Exploratory Data Analysis -> outputs/plots/
python 02_preprocessing.py   # Feature engineering, holiday flags, train/val/test split
python 03_arima_model.py     # SARIMA model per junction
python 04_lstm_model.py      # LSTM model per junction (deep learning)
python 05_evaluation.py      # Compare SARIMA vs LSTM
python 06_visualizations.py  # Final dashboard + peak traffic analysis
```

Each script saves its outputs (plots, models, CSV results) automatically
into `outputs/`.

---

## 📁 Project Structure

```
smart_city_traffic/
├── data/
│   ├── traffic.csv                 # main training data
│   └── traffic_test_kaggle.csv     # Kaggle unlabeled test set
├── outputs/
│   ├── plots/                      # all generated charts
│   └── models/                     # saved models (.pkl, .keras) + scalers
├── 01_eda.py
├── 02_preprocessing.py
├── 03_arima_model.py
├── 04_lstm_model.py
├── 05_evaluation.py
├── 06_visualizations.py
├── requirements.txt
└── README.md
```

---

## 📊 Methodology

1. **EDA** – distribution per junction, hourly/daily/monthly traffic
   patterns, weekday vs weekend, correlation heatmap.
2. **Preprocessing** –
   - Holiday flag (`IsHoliday`) using a list of major Indian public holidays
   - Lag features (1hr, 2hr, 24hr ago) and rolling mean/std per junction
   - Cyclical encoding (sin/cos) for Hour, DayOfWeek, Month
   - 70/15/15 time-based train/val/test split (no shuffling — preserves time order)
   - MinMax scaling
3. **Modeling**
   - **SARIMA(1,d,1)(1,1,1,24)** per junction — captures daily seasonality
   - **LSTM** (3-layer, 128→64→32 units) per junction — sequence length 24 hrs
4. **Evaluation** – MAE, RMSE, MAPE for both models, per junction, with
   comparison charts and a final model recommendation.
5. **Visualization** – master analytical dashboard + peak-hour/peak-day
   analysis per junction for infrastructure planning.

---

## 📌 Notes for Infrastructure Planning

- Each junction's **peak hour** and **peak day of week** are printed by
  `06_visualizations.py` — use these to plan signal timing / lane changes.
- Holiday vs non-holiday boxplots (`outputs/plots/12_holiday_vs_regular.png`)
  show how traffic differs on special occasions — useful for planning
  temporary traffic diversions during festivals/holidays.
- The trained models can be reloaded (`outputs/models/`) to forecast future
  traffic for proactive congestion management.
