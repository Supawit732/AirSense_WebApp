"""
Daily PM2.5 AQ Level Prediction (Next-Day Forecasting)
Features: lag_1..lag_7 (past 7 days PM2.5), rolling stats, temporal features, station ID
Target  : next day's AQ Level (5 classes)
Models  : J48 Decision Tree, Naive Bayes, MLP, Random Forest (same as annual)
"""
import os
import pickle
import warnings
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, cross_val_predict, StratifiedKFold
from sklearn.metrics import confusion_matrix
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "Data_set")
TIMESERIES_CSV = os.path.join(DATA_DIR, "dataset_timeseries.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
HEATMAP_DIR = os.path.join(BASE_DIR, "static", "confusion_heatmaps")

# AQ Level thresholds (µg/m³ daily PM2.5)
def pm25_to_aq(val):
    if pd.isna(val):
        return np.nan
    if val <= 15:
        return "Excellent"
    elif val <= 25:
        return "Good"
    elif val <= 37.5:
        return "Moderate"
    elif val <= 75:
        return "Unhealthy_Sensitive"
    else:
        return "Unhealthy"


# ---------------------------------------------------------------------------
# 1. Load from Data_set/dataset_timeseries.csv
# ---------------------------------------------------------------------------

def load_daily_data():
    if not os.path.exists(TIMESERIES_CSV):
        raise FileNotFoundError(f"Timeseries dataset not found: {TIMESERIES_CSV}")

    print(f"Loading: {TIMESERIES_CSV}")
    df = pd.read_csv(TIMESERIES_CSV)

    # Parse date (format DD/MM/YYYY in CSV)
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"])

    # Wide → long: Date + station columns → Date, Station, PM25
    station_cols = [c for c in df.columns if c != "Date"]
    df_long = df.melt(id_vars="Date", value_vars=station_cols,
                      var_name="Station", value_name="PM25")
    df_long["PM25"] = pd.to_numeric(df_long["PM25"], errors="coerce")
    df_long = df_long.sort_values(["Station", "Date"]).reset_index(drop=True)

    # Clean station names
    df_long["Station"] = df_long["Station"].astype(str).str.strip()

    print(f"Rows (before feature engineering): {len(df_long):,}")
    print(f"Stations: {df_long['Station'].nunique()}")
    print(f"Date range: {df_long['Date'].min().date()} → {df_long['Date'].max().date()}")
    return df_long


# ---------------------------------------------------------------------------
# 2. Feature Engineering
# ---------------------------------------------------------------------------

def build_features(df_long):
    df = df_long.copy()

    # Sort to ensure correct lag ordering per station
    df = df.sort_values(["Station", "Date"]).reset_index(drop=True)

    # Lag features: PM2.5 for past 7 days
    for lag in range(1, 8):
        df[f"lag_{lag}"] = df.groupby("Station")["PM25"].shift(lag)

    # Rolling statistics (7-day window using lags)
    lag_cols = [f"lag_{i}" for i in range(1, 8)]
    df["roll_mean_7"] = df[lag_cols].mean(axis=1)
    df["roll_max_7"]  = df[lag_cols].max(axis=1)
    df["roll_min_7"]  = df[lag_cols].min(axis=1)
    df["roll_std_7"]  = df[lag_cols].std(axis=1)

    # Trend: lag_1 - lag_7
    df["trend_7d"] = df["lag_1"] - df["lag_7"]

    # Temporal features
    df["Month"]      = df["Date"].dt.month
    df["DayOfYear"]  = df["Date"].dt.dayofyear
    df["DayOfWeek"]  = df["Date"].dt.dayofweek
    # Thai hot/smoke season: Jan–Apr = 1, May–Sep = 2, Oct–Dec = 3
    df["Season"] = df["Month"].map(
        {1:1, 2:1, 3:1, 4:1, 5:2, 6:2, 7:2, 8:2, 9:2, 10:3, 11:3, 12:3}
    )

    # Target: NEXT day's AQ Level (shift -1 per station)
    df["Next_PM25"]  = df.groupby("Station")["PM25"].shift(-1)
    df["AQ_Level"]   = df["Next_PM25"].apply(pm25_to_aq)

    # Drop rows with missing lags, target, or PM25
    df = df.dropna(subset=lag_cols + ["AQ_Level", "PM25"])

    print(f"\nRows after feature engineering: {len(df):,}")
    print(f"Class distribution:\n{df['AQ_Level'].value_counts().to_string()}")

    return df


FEATURE_COLS = [
    "Station",
    "lag_1", "lag_2", "lag_3", "lag_4", "lag_5", "lag_6", "lag_7",
    "roll_mean_7", "roll_max_7", "roll_min_7", "roll_std_7", "trend_7d",
    "Month", "DayOfYear", "DayOfWeek", "Season",
]
CAT_COLS = ["Station"]
NUM_COLS = [c for c in FEATURE_COLS if c not in CAT_COLS]


# ---------------------------------------------------------------------------
# 3. Build preprocessor & models
# ---------------------------------------------------------------------------

def plot_confusion_matrix_heatmap(cm, classes, title, save_path):
    """Save confusion matrix as heatmap PNG."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=classes, yticklabels=classes,
        ax=ax, cbar_kws={"label": "Count"},
        linewidths=0.5, linecolor="gray",
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()


def build_preprocessor(X):
    station_cats = sorted(X["Station"].unique().tolist())
    cat_transformer = OrdinalEncoder(
        categories=[station_cats],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )
    preprocessor = ColumnTransformer([
        ("cat", cat_transformer, CAT_COLS),
        ("num", StandardScaler(), NUM_COLS),
    ])
    return preprocessor


def build_models(preprocessor):
    return {
        "J48_DecisionTree": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", DecisionTreeClassifier(criterion="entropy", random_state=42)),
        ]),
        "NaiveBayes": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", GaussianNB()),
        ]),
        "MLP": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", MLPClassifier(
                hidden_layer_sizes=(100, 50),
                max_iter=500, random_state=42,
            )),
        ]),
        "RandomForest": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=50, max_depth=12,
                min_samples_leaf=10, n_jobs=1, random_state=42,
            )),
        ]),
    }


# ---------------------------------------------------------------------------
# 4. Train & save
# ---------------------------------------------------------------------------

def train_and_save():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("=" * 60)
    print("Loading daily data...")
    df_long = load_daily_data()

    print("\nBuilding features...")
    df = build_features(df_long)

    X = df[FEATURE_COLS]
    y = df["AQ_Level"]

    preprocessor = build_preprocessor(X)
    models = build_models(preprocessor)

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    print("\n" + "=" * 60)
    print("Training models...")
    print("=" * 60)

    classes_ordered = sorted(y.unique().tolist())

    for name, pipeline in models.items():
        print(f"\n[{name}]")
        scores = cross_val_score(pipeline, X, y, cv=cv,
                                 scoring="accuracy", n_jobs=1)
        print(f"  CV Accuracy : {scores.mean():.4f} ± {scores.std():.4f}")

        pipeline.fit(X, y)

        # Out-of-fold predictions for confusion matrix
        y_pred = cross_val_predict(pipeline, X, y, cv=cv, n_jobs=1)
        cm = confusion_matrix(y, y_pred, labels=classes_ordered)

        # Save CM as JSON
        cm_path = os.path.join(MODELS_DIR, f"daily_cm_{name}.json")
        with open(cm_path, "w") as f:
            json.dump({"matrix": cm.tolist(), "classes": classes_ordered}, f, indent=2)
        print(f"  Confusion matrix → {cm_path}")

        # Save heatmap PNG
        display_name = name.replace("_", " ")
        heatmap_path = os.path.join(HEATMAP_DIR, f"daily_{name}.png")
        plot_confusion_matrix_heatmap(
            cm, classes_ordered,
            f"Next-Day — {display_name}",
            heatmap_path,
        )
        print(f"  Heatmap → {heatmap_path}")

        # Full training report
        y_train_pred = pipeline.predict(X)
        print(f"  Train Acc   : {(y_train_pred == y).mean():.4f}")

        path = os.path.join(MODELS_DIR, f"daily_{name}.pkl")
        with open(path, "wb") as f:
            pickle.dump(pipeline, f)
        print(f"  Saved → {path}")

    # Save metadata
    meta = {
        "feature_cols": FEATURE_COLS,
        "cat_cols": CAT_COLS,
        "num_cols": NUM_COLS,
        "station_values": sorted(X["Station"].unique().tolist()),
        "classes": sorted(y.unique().tolist()),
        "lag_days": 7,
    }
    meta_path = os.path.join(MODELS_DIR, "daily_metadata.pkl")
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)

    print(f"\nMetadata saved → {meta_path}")
    print("\n✓ All daily models trained and saved.")


if __name__ == "__main__":
    train_and_save()
