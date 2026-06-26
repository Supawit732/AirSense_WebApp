import os
import pickle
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

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "pm25_weather_weka.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
HEATMAP_DIR = os.path.join(BASE_DIR, "static", "confusion_heatmaps")

FEATURE_COLS = [
    "Year", "Zone", "Province",
    "PM25_Max", "PM25_Min", "PM25_Range",
    "Exceed_Count", "Total_Days", "Exceed_Pct",
    "Temp_Avg_C", "Humidity_Avg_Pct", "WindSpeed_Max_Avg_kmh", "Rain_Total_mm",
]
TARGET_COL = "AQ_Level"
CAT_COLS = ["Zone", "Province"]
NUM_COLS = [c for c in FEATURE_COLS if c not in CAT_COLS]


def load_data():
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()
    return X, y


def build_preprocessor(X):
    zone_categories = sorted(X["Zone"].unique().tolist())
    province_categories = sorted(X["Province"].unique().tolist())

    cat_transformer = OrdinalEncoder(
        categories=[zone_categories, province_categories],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )
    num_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", cat_transformer, CAT_COLS),
            ("num", num_transformer, NUM_COLS),
        ]
    )
    return preprocessor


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
                max_iter=1000,
                random_state=42,
            )),
        ]),
        "RandomForest": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=-1,
            )),
        ]),
    }


def train_and_save():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("Loading data...")
    X, y = load_data()
    print(f"  Dataset: {len(X)} rows, {len(FEATURE_COLS)} features")
    print(f"  Class distribution:\n{y.value_counts().to_string()}\n")

    preprocessor = build_preprocessor(X)
    models = build_models(preprocessor)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    classes_ordered = sorted(y.unique().tolist())

    for name, pipeline in models.items():
        print(f"Training {name}...")
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=1)
        print(f"  CV Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")

        pipeline.fit(X, y)

        # Out-of-fold predictions for confusion matrix
        y_pred = cross_val_predict(pipeline, X, y, cv=cv, n_jobs=1)
        cm = confusion_matrix(y, y_pred, labels=classes_ordered)

        # Save CM as JSON
        cm_path = os.path.join(MODELS_DIR, f"annual_cm_{name}.json")
        with open(cm_path, "w") as f:
            json.dump({"matrix": cm.tolist(), "classes": classes_ordered}, f, indent=2)
        print(f"  Confusion matrix → {cm_path}")

        # Save heatmap PNG
        display_name = name.replace("_", " ")
        heatmap_path = os.path.join(HEATMAP_DIR, f"annual_{name}.png")
        plot_confusion_matrix_heatmap(
            cm, classes_ordered,
            f"Annual — {display_name}",
            heatmap_path,
        )
        print(f"  Heatmap → {heatmap_path}")

        model_path = os.path.join(MODELS_DIR, f"{name}.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(pipeline, f)
        print(f"  Saved → {model_path}\n")

    metadata = {
        "feature_cols": FEATURE_COLS,
        "cat_cols": CAT_COLS,
        "num_cols": NUM_COLS,
        "target_col": TARGET_COL,
        "zone_values": sorted(X["Zone"].unique().tolist()),
        "province_values": sorted(X["Province"].unique().tolist()),
        "zone_province_map": (
            X.groupby("Zone")["Province"]
            .apply(lambda s: sorted(s.unique().tolist()))
            .to_dict()
        ),
        "classes": sorted(y.unique().tolist()),
    }
    meta_path = os.path.join(MODELS_DIR, "metadata.pkl")
    with open(meta_path, "wb") as f:
        pickle.dump(metadata, f)
    print(f"Metadata saved → {meta_path}")
    print("\nDone! All models trained and saved.")


if __name__ == "__main__":
    train_and_save()
