import os
import json
import pickle
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from datetime import datetime

BASE_DIR = os.path.dirname(__file__)
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Load station name mapping (code → English name)
_sn_path = os.path.join(BASE_DIR, "station_names.json")
STATION_NAMES: dict = {}
if os.path.exists(_sn_path):
    with open(_sn_path, encoding="utf-8") as f:
        STATION_NAMES = json.load(f)

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load annual models & metadata
# ---------------------------------------------------------------------------

def load_annual_models():
    meta_path = os.path.join(MODELS_DIR, "metadata.pkl")
    if not os.path.exists(meta_path):
        raise RuntimeError("Annual models not found. Run train_models.py first.")
    with open(meta_path, "rb") as f:
        metadata = pickle.load(f)
    model_names = ["J48_DecisionTree", "NaiveBayes", "MLP", "RandomForest"]
    models = {}
    for name in model_names:
        with open(os.path.join(MODELS_DIR, f"{name}.pkl"), "rb") as f:
            models[name] = pickle.load(f)
    return models, metadata


def load_daily_models():
    meta_path = os.path.join(MODELS_DIR, "daily_metadata.pkl")
    if not os.path.exists(meta_path):
        raise RuntimeError("Daily models not found. Run train_daily_models.py first.")
    with open(meta_path, "rb") as f:
        metadata = pickle.load(f)
    model_names = ["J48_DecisionTree", "NaiveBayes", "MLP", "RandomForest"]
    models = {}
    for name in model_names:
        with open(os.path.join(MODELS_DIR, f"daily_{name}.pkl"), "rb") as f:
            models[name] = pickle.load(f)
    return models, metadata


try:
    ANNUAL_MODELS, ANNUAL_META = load_annual_models()
    print("Annual models loaded.")
except RuntimeError as e:
    ANNUAL_MODELS, ANNUAL_META = {}, {}
    print(f"WARNING: {e}")

try:
    DAILY_MODELS, DAILY_META = load_daily_models()
    print("Daily models loaded.")
except RuntimeError as e:
    DAILY_MODELS, DAILY_META = {}, {}
    print(f"WARNING: {e}")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

REPORT_DIR = os.path.join(BASE_DIR, "reports")
ANNUAL_CSV = os.path.join(BASE_DIR, "pm25_weather_weka.csv")


def _parse_float_in_range(data, key, min_value=None, max_value=None):
    value = float(data[key])
    if min_value is not None and value < min_value:
        raise ValueError(f"{key} must be >= {min_value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{key} must be <= {max_value}")
    return value


def _parse_int_in_range(data, key, min_value=None, max_value=None):
    value = int(data[key])
    if min_value is not None and value < min_value:
        raise ValueError(f"{key} must be >= {min_value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{key} must be <= {max_value}")
    return value

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/dashboard")
def dashboard_page():
    """Standalone dashboard page (charts + KPIs)."""
    return render_template("dashboard.html")


@app.route("/api/dashboard")
def dashboard():
    """Summary for dashboard: comparison report (if any) + models status."""
    out = {
        "annual_loaded": bool(ANNUAL_MODELS),
        "daily_loaded": bool(DAILY_MODELS),
        "annual_classes": ANNUAL_META.get("classes", []) if ANNUAL_META else [],
        "daily_classes": DAILY_META.get("classes", []) if DAILY_META else [],
        "best_dataset": None,
        "best_model": None,
        "best_cv_accuracy": None,
        "comparison": [],
        "average": {},
    }
    report_path = os.path.join(REPORT_DIR, "daily_comparison_report.json")
    if os.path.exists(report_path):
        try:
            with open(report_path, encoding="utf-8") as f:
                data = json.load(f)
            out["best_dataset"] = data.get("best", {}).get("dataset")
            out["best_model"] = data.get("best", {}).get("model")
            out["best_cv_accuracy"] = data.get("best", {}).get("mean_accuracy")
            out["comparison"] = data.get("comparison", [])
            out["average"] = data.get("average", {})
        except Exception:
            app.logger.exception("Failed to read dashboard report JSON.")
    if DAILY_META and out["best_dataset"] is None:
        out["best_dataset"] = DAILY_META.get("best_dataset")
        out["best_model"] = DAILY_META.get("best_model")
        out["best_cv_accuracy"] = DAILY_META.get("best_cv_accuracy")
    return jsonify(out)


@app.route("/api/dashboard/charts")
def dashboard_charts():
    """Chart-ready data: annual PM2.5 by year, AQ distribution, and comparison."""
    out = {
        "comparison": [],
        "annual_by_year": [],
        "aq_distribution": [],
        "zones": [],
    }
    report_path = os.path.join(REPORT_DIR, "daily_comparison_report.json")
    if os.path.exists(report_path):
        try:
            with open(report_path, encoding="utf-8") as f:
                data = json.load(f)
            out["comparison"] = data.get("comparison", [])
        except Exception:
            app.logger.exception("Failed to read chart comparison report.")

    if os.path.exists(ANNUAL_CSV):
        try:
            df = pd.read_csv(ANNUAL_CSV)
            if "Year" in df.columns:
                by_year = df.groupby("Year").agg(
                    count=("Year", "count"),
                    pm25_max_avg=("PM25_Max", "mean"),
                    pm25_avg_yr=("PM25_Avg_1yr", "mean"),
                ).reset_index()
                out["annual_by_year"] = [
                    {
                        "year": int(row["Year"]),
                        "count": int(row["count"]),
                        "pm25_max_avg": round(float(row["pm25_max_avg"]), 1),
                        "pm25_avg_yr": round(float(row["pm25_avg_yr"]), 1),
                    }
                    for _, row in by_year.iterrows()
                ]
            if "AQ_Level" in df.columns:
                aq_counts = df["AQ_Level"].value_counts()
                out["aq_distribution"] = [
                    {"level": str(k), "count": int(v)} for k, v in aq_counts.items()
                ]
            if "Zone" in df.columns:
                vc = df["Zone"].value_counts().head(12).reset_index()
                vc.columns = ["zone", "count"]
                out["zones"] = [{"zone": r["zone"], "count": int(r["count"])} for _, r in vc.iterrows()]
        except Exception:
            app.logger.exception("Failed to build dashboard chart data.")
    return jsonify(out)


@app.route("/api/zones-provinces")
def zones_provinces():
    if not ANNUAL_META:
        return jsonify({"error": "Models not loaded"}), 503
    return jsonify(ANNUAL_META["zone_province_map"])


def _station_sort_key(code: str):
    """Sort numeric codes (02T→2, 100T→100) before BKP/others."""
    import re
    m = re.match(r'^(\d+)', code)
    if m:
        return (0, int(m.group(1)), code)
    return (1, 0, code)


@app.route("/api/stations")
def stations():
    if not DAILY_META:
        return jsonify({"error": "Daily models not loaded"}), 503
    # Human-readable aliases for codes with special characters
    CODE_ALIASES = {
        "72T(เก่า)": ("72T-Old", "Queen Sirikit Park, Mae Hong Son (Old Site)"),
        "72T(ใหม่)": ("72T-New", "Queen Sirikit Park, Loei (New Site)"),
    }

    result = []
    for code in sorted(DAILY_META["station_values"], key=_station_sort_key):
        # Apply alias override first
        if code in CODE_ALIASES:
            display_code, display_name = CODE_ALIASES[code]
            result.append({
                "code": code,
                "name": display_name,
                "label": f"{display_code} — {display_name}",
            })
            continue

        info = STATION_NAMES.get(code.upper(), {})
        if isinstance(info, dict):
            name = info.get("nameEN", "").strip()
        else:
            name = str(info).split(" — ")[0].strip()
        if not name or name.upper() == code.upper():
            result.append({"code": code, "name": code, "label": code})
        else:
            result.append({"code": code, "name": name, "label": f"{code} — {name}"})
    return jsonify(result)


# ── Annual prediction ──────────────────────────────────────────────────────

@app.route("/api/predict", methods=["POST"])
def predict():
    if not ANNUAL_MODELS:
        return jsonify({"error": "Annual models not loaded. Run train_models.py first."}), 503

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Request body must be JSON object."}), 400
    required = ["year", "zone", "province", "pm25_max", "pm25_min",
                "exceed_count", "total_days", "temp_avg_c",
                "humidity_avg_pct", "windspeed_max_avg_kmh", "rain_total_mm"]
    missing = [k for k in required if k not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        year = _parse_int_in_range(data, "year", min_value=1900, max_value=2100)
        zone = str(data["zone"]).strip()
        province = str(data["province"]).strip()
        if not zone:
            raise ValueError("zone must not be empty")
        if not province:
            raise ValueError("province must not be empty")
        if ANNUAL_META:
            if zone not in ANNUAL_META.get("zone_values", []):
                raise ValueError("zone is not in trained metadata")
            if province not in ANNUAL_META.get("province_values", []):
                raise ValueError("province is not in trained metadata")

        pm25_max = _parse_float_in_range(data, "pm25_max", min_value=0.0, max_value=2000.0)
        pm25_min = _parse_float_in_range(data, "pm25_min", min_value=0.0, max_value=2000.0)
        if pm25_min > pm25_max:
            raise ValueError("pm25_min must be <= pm25_max")
        pm25_range = round(pm25_max - pm25_min, 4)
        exceed_count = _parse_float_in_range(data, "exceed_count", min_value=0.0, max_value=366.0)
        total_days = _parse_float_in_range(data, "total_days", min_value=1.0, max_value=366.0)
        if exceed_count > total_days:
            raise ValueError("exceed_count must be <= total_days")
        exceed_pct = round(exceed_count / total_days * 100, 4)
        temp_avg_c = _parse_float_in_range(data, "temp_avg_c", min_value=-50.0, max_value=60.0)
        humidity_avg_pct = _parse_float_in_range(data, "humidity_avg_pct", min_value=0.0, max_value=100.0)
        windspeed_max_avg_kmh = _parse_float_in_range(
            data, "windspeed_max_avg_kmh", min_value=0.0, max_value=300.0
        )
        rain_total_mm = _parse_float_in_range(data, "rain_total_mm", min_value=0.0, max_value=5000.0)

        row = pd.DataFrame([{
            "Year": year,
            "Zone": zone,
            "Province": province,
            "PM25_Max": pm25_max,
            "PM25_Min": pm25_min,
            "PM25_Range": pm25_range,
            "Exceed_Count": exceed_count,
            "Total_Days": total_days,
            "Exceed_Pct": exceed_pct,
            "Temp_Avg_C": temp_avg_c,
            "Humidity_Avg_Pct": humidity_avg_pct,
            "WindSpeed_Max_Avg_kmh": windspeed_max_avg_kmh,
            "Rain_Total_mm": rain_total_mm,
        }])
    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid input: {e}"}), 400

    display_names = {
        "J48_DecisionTree": "J48 Decision Tree",
        "NaiveBayes": "Naive Bayes",
        "MLP": "MLP Neural Network",
        "RandomForest": "Random Forest",
    }
    results = {}
    for name, pipeline in ANNUAL_MODELS.items():
        pred = pipeline.predict(row)[0]
        proba_arr = pipeline.predict_proba(row)[0]
        classes = pipeline.classes_.tolist()
        results[name] = {
            "display_name": display_names[name],
            "prediction": pred,
            "confidence": round(float(np.max(proba_arr)) * 100, 1),
            "probabilities": {c: round(float(p) * 100, 1) for c, p in zip(classes, proba_arr)},
        }

    return jsonify({"inputs": {"pm25_range": pm25_range, "exceed_pct": exceed_pct},
                    "predictions": results})


# ── Daily (next-day) prediction ────────────────────────────────────────────

@app.route("/api/predict-daily", methods=["POST"])
def predict_daily():
    if not DAILY_MODELS:
        return jsonify({"error": "Daily models not loaded. Run train_daily_models.py first."}), 503

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Request body must be JSON object."}), 400

    required = ["station", "date", "lag_1", "lag_2", "lag_3",
                "lag_4", "lag_5", "lag_6", "lag_7"]
    missing = [k for k in required if k not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        station = str(data["station"]).strip()
        if not station:
            raise ValueError("station must not be empty")
        if DAILY_META and station not in DAILY_META.get("station_values", []):
            raise ValueError("station is not in trained metadata")
        date_str = str(data["date"])
        dt = datetime.strptime(date_str, "%Y-%m-%d")

        lags = [_parse_float_in_range(data, f"lag_{i}", min_value=0.0, max_value=2000.0) for i in range(1, 8)]
        lag_vals = {f"lag_{i}": lags[i - 1] for i in range(1, 8)}

        roll_mean = np.mean(lags)
        roll_max  = np.max(lags)
        roll_min  = np.min(lags)
        roll_std  = float(np.std(lags))
        trend_7d  = lags[0] - lags[6]

        row = pd.DataFrame([{
            "Station": station,
            **lag_vals,
            "roll_mean_7": roll_mean,
            "roll_max_7":  roll_max,
            "roll_min_7":  roll_min,
            "roll_std_7":  roll_std,
            "trend_7d":    trend_7d,
            "Month":       dt.month,
            "DayOfYear":   dt.timetuple().tm_yday,
            "DayOfWeek":   dt.weekday(),
            "Season":      1 if dt.month in [1,2,3,4] else (2 if dt.month in [5,6,7,8,9] else 3),
        }])
    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid input: {e}"}), 400

    display_names = {
        "J48_DecisionTree": "J48 Decision Tree",
        "NaiveBayes":       "Naive Bayes",
        "MLP":              "MLP Neural Network",
        "RandomForest":     "Random Forest",
    }
    results = {}
    for name, pipeline in DAILY_MODELS.items():
        pred = pipeline.predict(row)[0]
        proba_arr = pipeline.predict_proba(row)[0]
        classes = pipeline.classes_.tolist()
        results[name] = {
            "display_name": display_names[name],
            "prediction": pred,
            "confidence": round(float(np.max(proba_arr)) * 100, 1),
            "probabilities": {c: round(float(p) * 100, 1) for c, p in zip(classes, proba_arr)},
        }

    computed = {
        "roll_mean_7": round(roll_mean, 2),
        "roll_max_7":  round(roll_max, 2),
        "roll_min_7":  round(roll_min, 2),
        "trend_7d":    round(trend_7d, 2),
    }
    return jsonify({"computed": computed, "predictions": results})


if __name__ == "__main__":
    app.run(
        debug=os.getenv("FLASK_DEBUG", "0") == "1",
        port=int(os.getenv("PORT", "5001")),
    )
