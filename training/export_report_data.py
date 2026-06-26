"""
Export data for report: Feature Importance (4.2) and Decision Tree rules (4.3).
Run from project root: python export_report_data.py
Outputs: reports/feature_importance_annual.csv, feature_importance_daily.csv,
         reports/decision_tree_rules_annual.txt, decision_tree_rules_daily.txt
"""
import os
import pickle
from sklearn.tree import _tree

BASE_DIR = os.path.dirname(__file__)
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")


def get_feature_names_from_metadata(meta, cat_cols, num_cols):
    """Order: cat columns first, then num (same as ColumnTransformer)."""
    return list(cat_cols) + list(num_cols)


def get_tree_rules_text(clf, feature_names, class_names):
    """Export decision tree logic as human-readable text (similar to export_text but with feature names)."""
    tree = clf.tree_
    n_nodes = tree.node_count
    children_left = tree.children_left
    children_right = tree.children_right
    feature = tree.feature
    threshold = tree.threshold
    value = tree.value  # (n_nodes, 1, n_classes)

    def recurse(node_id, depth, prefix):
        lines = []
        indent = "  " * depth
        if children_left[node_id] == children_right[node_id]:  # leaf
            class_idx = value[node_id].argmax()
            cls = class_names[class_idx] if class_idx < len(class_names) else str(class_idx)
            samples = int(value[node_id].sum())
            lines.append(f"{indent}→ Leaf: {cls} (samples={samples})")
            return lines
        fname = feature_names[feature[node_id]] if feature[node_id] >= 0 else "?"
        th = threshold[node_id]
        lines.append(f"{indent}if {fname} <= {th:.4f}:")
        lines.extend(recurse(children_left[node_id], depth + 1, prefix + "  "))
        lines.append(f"{indent}else:")
        lines.extend(recurse(children_right[node_id], depth + 1, prefix + "  "))
        return lines

    return "\n".join(recurse(0, 0, ""))


def export_annual():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    meta_path = os.path.join(MODELS_DIR, "metadata.pkl")
    if not os.path.exists(meta_path):
        print("Annual metadata not found. Run train_models.py first.")
        return
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    cat_cols = meta.get("cat_cols", ["Zone", "Province"])
    num_cols = meta.get("num_cols", [c for c in meta.get("feature_cols", []) if c not in cat_cols])
    feature_names = get_feature_names_from_metadata(meta, cat_cols, num_cols)
    classes = meta.get("classes", [])

    results = []
    for name in ["J48_DecisionTree", "RandomForest"]:
        path = os.path.join(MODELS_DIR, f"{name}.pkl")
        if not os.path.exists(path):
            continue
        with open(path, "rb") as f:
            pipeline = pickle.load(f)
        clf = pipeline.named_steps["classifier"]
        if hasattr(clf, "feature_importances_"):
            imp = clf.feature_importances_
            for i, fn in enumerate(feature_names):
                results.append({"model": name, "feature": fn, "importance": imp[i]})
        if name == "J48_DecisionTree" and hasattr(clf, "tree_"):
            rules = get_tree_rules_text(clf, feature_names, classes)
            out_path = os.path.join(REPORTS_DIR, "decision_tree_rules_annual.txt")
            with open(out_path, "w", encoding="utf-8") as f:
                f.write("Decision Tree (Annual) – Logic\n")
                f.write("=" * 50 + "\n\n")
                f.write(rules)
            print(f"Written: {out_path}")

    if results:
        import csv
        out_path = os.path.join(REPORTS_DIR, "feature_importance_annual.csv")
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["model", "feature", "importance"])
            w.writeheader()
            w.writerows(results)
        print(f"Written: {out_path}")


def export_daily():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    meta_path = os.path.join(MODELS_DIR, "daily_metadata.pkl")
    if not os.path.exists(meta_path):
        print("Daily metadata not found. Run train_daily_models.py or train_daily_compare.py first.")
        return
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    feature_cols = meta.get("feature_cols", [])
    cat_cols = meta.get("cat_cols", ["Station"])
    num_cols = [c for c in feature_cols if c not in cat_cols]
    feature_names = get_feature_names_from_metadata(meta, cat_cols, num_cols)
    classes = meta.get("classes", [])

    results = []
    for name in ["J48_DecisionTree", "RandomForest"]:
        path = os.path.join(MODELS_DIR, f"daily_{name}.pkl")
        if not os.path.exists(path):
            continue
        with open(path, "rb") as f:
            pipeline = pickle.load(f)
        clf = pipeline.named_steps["classifier"]
        if hasattr(clf, "feature_importances_"):
            imp = clf.feature_importances_
            for i, fn in enumerate(feature_names):
                results.append({"model": name, "feature": fn, "importance": imp[i]})
        if name == "J48_DecisionTree" and hasattr(clf, "tree_"):
            rules = get_tree_rules_text(clf, feature_names, classes)
            out_path = os.path.join(REPORTS_DIR, "decision_tree_rules_daily.txt")
            with open(out_path, "w", encoding="utf-8") as f:
                f.write("Decision Tree (Daily / Next-day) – Logic\n")
                f.write("=" * 50 + "\n\n")
                f.write(rules)
            print(f"Written: {out_path}")

    if results:
        import csv
        out_path = os.path.join(REPORTS_DIR, "feature_importance_daily.csv")
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["model", "feature", "importance"])
            w.writeheader()
            w.writerows(results)
        print(f"Written: {out_path}")


if __name__ == "__main__":
    print("Exporting Annual model report data...")
    export_annual()
    print("\nExporting Daily model report data...")
    export_daily()
    print("\nDone.")
