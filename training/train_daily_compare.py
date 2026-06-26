"""
Daily PM2.5 Next-Day Prediction: Compare Timeseries vs Classification dataset.
Trains on both Data_set/dataset_timeseries.csv and Data_set/dataset_classification.csv,
then outputs a comparison summary and the best result.
"""
import os
import pickle
import json
import warnings
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, cross_val_predict, StratifiedKFold
from sklearn.metrics import confusion_matrix

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "Data_set")
TIMESERIES_CSV = os.path.join(DATA_DIR, "dataset_timeseries.csv")
CLASSIFICATION_CSV = os.path.join(DATA_DIR, "dataset_classification.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
HEATMAP_DIR = os.path.join(BASE_DIR, "static", "confusion_heatmaps")

# Import shared logic from train_daily_models
from train_daily_models import (
    build_features,
    FEATURE_COLS,
    CAT_COLS,
    NUM_COLS,
    build_preprocessor,
    build_models,
    plot_confusion_matrix_heatmap,
)


def load_timeseries_data():
    """Load from dataset_timeseries.csv (wide → long)."""
    if not os.path.exists(TIMESERIES_CSV):
        raise FileNotFoundError(f"Not found: {TIMESERIES_CSV}")
    df = pd.read_csv(TIMESERIES_CSV)
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"])
    station_cols = [c for c in df.columns if c != "Date"]
    df_long = df.melt(id_vars="Date", value_vars=station_cols, var_name="Station", value_name="PM25")
    df_long["PM25"] = pd.to_numeric(df_long["PM25"], errors="coerce")
    df_long["Station"] = df_long["Station"].astype(str).str.strip()
    df_long = df_long.sort_values(["Station", "Date"]).reset_index(drop=True)
    return df_long


def load_classification_data():
    """Load from dataset_classification.csv (already long). Normalize AQ labels."""
    if not os.path.exists(CLASSIFICATION_CSV):
        raise FileNotFoundError(f"Not found: {CLASSIFICATION_CSV}")
    df = pd.read_csv(CLASSIFICATION_CSV)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date", "PM25"])
    df["PM25"] = pd.to_numeric(df["PM25"], errors="coerce")
    df["Station"] = df["Station"].astype(str).str.strip()
    # Normalize AQ level to match timeseries (Unhealthy_sensitive → Unhealthy_Sensitive)
    aq_map = {
        "Unhealthy_sensitive": "Unhealthy_Sensitive",
        "Unhealthy_Sensitive": "Unhealthy_Sensitive",
        "Excellent": "Excellent",
        "Good": "Good",
        "Moderate": "Moderate",
        "Unhealthy": "Unhealthy",
    }
    df["Air_Quality_Level"] = df["Air_Quality_Level"].replace(aq_map)
    df = df.sort_values(["Station", "Date"]).reset_index(drop=True)
    return df


def build_features_from_classification(df_class):
    """Build same lag/temporal features; target = next day's Air_Quality_Level."""
    df = df_class.copy()
    df = df.sort_values(["Station", "Date"]).reset_index(drop=True)

    for lag in range(1, 8):
        df[f"lag_{lag}"] = df.groupby("Station")["PM25"].shift(lag)

    lag_cols = [f"lag_{i}" for i in range(1, 8)]
    df["roll_mean_7"] = df[lag_cols].mean(axis=1)
    df["roll_max_7"] = df[lag_cols].max(axis=1)
    df["roll_min_7"] = df[lag_cols].min(axis=1)
    df["roll_std_7"] = df[lag_cols].std(axis=1)
    df["trend_7d"] = df["lag_1"] - df["lag_7"]

    df["Month"] = df["Date"].dt.month
    df["DayOfYear"] = df["Date"].dt.dayofyear
    df["DayOfWeek"] = df["Date"].dt.dayofweek
    df["Season"] = df["Month"].map(
        {1: 1, 2: 1, 3: 1, 4: 1, 5: 2, 6: 2, 7: 2, 8: 2, 9: 2, 10: 3, 11: 3, 12: 3}
    )

    # Target = next day's AQ level (from classification label)
    df["AQ_Level"] = df.groupby("Station")["Air_Quality_Level"].shift(-1)

    df = df.dropna(subset=lag_cols + ["AQ_Level", "PM25"])
    return df


def train_and_evaluate(X, y, dataset_name, cv_splits=3):
    """Train 4 models, return CV accuracies and fitted pipelines."""
    preprocessor = build_preprocessor(X)
    models = build_models(preprocessor)
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    results = {}
    pipelines = {}

    for name, pipeline in models.items():
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=1)
        mean_acc = float(scores.mean())
        std_acc = float(scores.std())
        pipeline.fit(X, y)
        results[name] = {"mean_accuracy": mean_acc, "std_accuracy": std_acc}
        pipelines[name] = pipeline

    return results, pipelines, X, y, cv


def run_comparison(subsample=None):
    """
    subsample: if set (e.g. 50000), use a random sample of rows for faster run.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    print("=" * 70)
    print("Daily Next-Day Prediction: Timeseries vs Classification Dataset")
    print("=" * 70)

    cv_splits = 3
    all_results = {}
    best_overall = {"dataset": None, "mean_accuracy": 0.0, "model": None}

    # ---------- 1. Timeseries ----------
    print("\n[1] Loading Timeseries dataset...")
    df_ts = load_timeseries_data()
    print(f"    Rows: {len(df_ts):,}, Stations: {df_ts['Station'].nunique()}")

    print("    Building features (lags, rolling, temporal)...")
    df_ts_feat = build_features(df_ts)
    if subsample and len(df_ts_feat) > subsample:
        df_ts_feat = df_ts_feat.sample(n=subsample, random_state=42)
        print(f"    (Subsampled to {len(df_ts_feat):,} rows)")
    X_ts = df_ts_feat[FEATURE_COLS]
    y_ts = df_ts_feat["AQ_Level"]
    print(f"    Samples: {len(X_ts):,}")

    print("    Training 4 models on Timeseries...")
    results_ts, pipelines_ts, _, _, _ = train_and_evaluate(X_ts, y_ts, "timeseries", cv_splits)
    all_results["timeseries"] = results_ts

    for name, r in results_ts.items():
        print(f"       {name}: {r['mean_accuracy']:.4f} ± {r['std_accuracy']:.4f}")
        avg = r["mean_accuracy"]
        if avg > best_overall["mean_accuracy"]:
            best_overall["dataset"] = "timeseries"
            best_overall["mean_accuracy"] = avg
            best_overall["model"] = name

    # ---------- 2. Classification ----------
    print("\n[2] Loading Classification dataset...")
    df_cl = load_classification_data()
    print(f"    Rows: {len(df_cl):,}, Stations: {df_cl['Station'].nunique()}")

    print("    Building features (lags, rolling, temporal)...")
    df_cl_feat = build_features_from_classification(df_cl)
    if subsample and len(df_cl_feat) > subsample:
        df_cl_feat = df_cl_feat.sample(n=subsample, random_state=42)
        print(f"    (Subsampled to {len(df_cl_feat):,} rows)")
    X_cl = df_cl_feat[FEATURE_COLS]
    y_cl = df_cl_feat["AQ_Level"]
    print(f"    Samples: {len(X_cl):,}")

    print("    Training 4 models on Classification...")
    results_cl, pipelines_cl, _, _, _ = train_and_evaluate(X_cl, y_cl, "classification", cv_splits)
    all_results["classification"] = results_cl

    for name, r in results_cl.items():
        print(f"       {name}: {r['mean_accuracy']:.4f} ± {r['std_accuracy']:.4f}")
        avg = r["mean_accuracy"]
        if avg > best_overall["mean_accuracy"]:
            best_overall["dataset"] = "classification"
            best_overall["mean_accuracy"] = avg
            best_overall["model"] = name

    # ---------- 3. Comparison table & summary ----------
    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY (CV Accuracy)")
    print("=" * 70)

    model_names = list(results_ts.keys())
    rows = []
    for name in model_names:
        ts_acc = results_ts[name]["mean_accuracy"]
        cl_acc = results_cl[name]["mean_accuracy"]
        winner = "Timeseries" if ts_acc >= cl_acc else "Classification"
        rows.append({
            "model": name,
            "timeseries": ts_acc,
            "classification": cl_acc,
            "winner": winner,
        })

    # Print table
    print(f"\n{'Model':<22} {'Timeseries':>12} {'Classification':>14} {'Winner':<14}")
    print("-" * 64)
    for r in rows:
        print(f"{r['model']:<22} {r['timeseries']:>12.4f} {r['classification']:>14.4f} {r['winner']:<14}")

    ts_mean = np.mean([results_ts[m]["mean_accuracy"] for m in model_names])
    cl_mean = np.mean([results_cl[m]["mean_accuracy"] for m in model_names])
    print("-" * 64)
    print(f"{'Average':<22} {ts_mean:>12.4f} {cl_mean:>14.4f}")

    print("\n" + "=" * 70)
    print("BEST RESULT")
    print("=" * 70)
    print(f"  Best dataset : {best_overall['dataset'].upper()}")
    print(f"  Best model   : {best_overall['model']}")
    print(f"  CV accuracy  : {best_overall['mean_accuracy']:.4f}")
    print("=" * 70)

    # ---------- 4. Save report (JSON + TXT) ----------
    report = {
        "comparison": rows,
        "average": {"timeseries": ts_mean, "classification": cl_mean},
        "best": best_overall,
        "all_results": all_results,
    }

    report_json = os.path.join(REPORT_DIR, "daily_comparison_report.json")
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nReport (JSON): {report_json}")

    report_txt = os.path.join(REPORT_DIR, "daily_comparison_report.txt")
    with open(report_txt, "w", encoding="utf-8") as f:
        f.write("Daily Next-Day AQ Prediction: Timeseries vs Classification\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"{'Model':<22} {'Timeseries':>12} {'Classification':>14} {'Winner':<14}\n")
        f.write("-" * 64 + "\n")
        for r in rows:
            f.write(f"{r['model']:<22} {r['timeseries']:>12.4f} {r['classification']:>14.4f} {r['winner']:<14}\n")
        f.write("-" * 64 + "\n")
        f.write(f"{'Average':<22} {ts_mean:>12.4f} {cl_mean:>14.4f}\n\n")
        f.write("BEST RESULT\n")
        f.write(f"  Dataset: {best_overall['dataset']}\n")
        f.write(f"  Model:   {best_overall['model']}\n")
        f.write(f"  CV Acc:  {best_overall['mean_accuracy']:.4f}\n")
    print(f"Report (TXT): {report_txt}")

    # ---------- 5. Save best dataset's models as the default daily models ----------
    if best_overall["dataset"] == "timeseries":
        pipelines_best = pipelines_ts
        X_best, y_best = X_ts, y_ts
        meta_stations = sorted(X_ts["Station"].unique().tolist())
    else:
        pipelines_best = pipelines_cl
        X_best, y_best = X_cl, y_cl
        meta_stations = sorted(X_cl["Station"].unique().tolist())

    classes_ordered = sorted(y_best.unique().tolist())
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)

    for name, pipeline in pipelines_best.items():
        path = os.path.join(MODELS_DIR, f"daily_{name}.pkl")
        with open(path, "wb") as f:
            pickle.dump(pipeline, f)
        # Confusion matrix and heatmap for best dataset
        y_pred = cross_val_predict(pipeline, X_best, y_best, cv=cv, n_jobs=1)
        cm = confusion_matrix(y_best, y_pred, labels=classes_ordered)
        cm_path = os.path.join(MODELS_DIR, f"daily_cm_{name}.json")
        with open(cm_path, "w") as f:
            json.dump({"matrix": cm.tolist(), "classes": classes_ordered}, f, indent=2)
        heatmap_path = os.path.join(HEATMAP_DIR, f"daily_{name}.png")
        plot_confusion_matrix_heatmap(
            cm, classes_ordered,
            f"Next-Day ({best_overall['dataset']}) — {name.replace('_', ' ')}",
            heatmap_path,
        )

    meta = {
        "feature_cols": FEATURE_COLS,
        "cat_cols": CAT_COLS,
        "num_cols": NUM_COLS,
        "station_values": meta_stations,
        "classes": classes_ordered,
        "lag_days": 7,
        "best_dataset": best_overall["dataset"],
        "best_model": best_overall["model"],
        "best_cv_accuracy": best_overall["mean_accuracy"],
    }
    meta_path = os.path.join(MODELS_DIR, "daily_metadata.pkl")
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)

    print(f"\nSaved best ({best_overall['dataset']}) models → {MODELS_DIR}")
    print(f"Saved metadata (best_dataset, best_model) → {meta_path}")
    print("\nDone.")


if __name__ == "__main__":
    import sys
    # Optional: python train_daily_compare.py 50000  → subsample to 50k rows for faster run
    subsample = int(sys.argv[1]) if len(sys.argv) > 1 else None
    run_comparison(subsample=subsample)
