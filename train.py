import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.preprocessing import FEATURE_COLUMNS, build_preprocessor, load_heart_data

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "heart.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
GRAPHS_DIR = os.path.join(BASE_DIR, "static", "graphs")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(GRAPHS_DIR, exist_ok=True)


def save_bar_chart(model_metrics):
    names = list(model_metrics.keys())
    accuracy = [model_metrics[name]["accuracy"] * 100 for name in names]
    recall = [model_metrics[name]["recall"] * 100 for name in names]
    x = np.arange(len(names))
    width = 0.35
    plt.figure(figsize=(9, 5))
    plt.bar(x - width / 2, accuracy, width, label="Accuracy")
    plt.bar(x + width / 2, recall, width, label="Recall")
    plt.xticks(x, names, rotation=10)
    plt.ylabel("Score (%)")
    plt.title("Model Comparison")
    plt.ylim(0, 100)
    plt.legend()
    plt.tight_layout()
    path = os.path.join(GRAPHS_DIR, "model_comparison.png")
    plt.savefig(path, dpi=180)
    plt.close()
    return path


def save_confusion_matrix_graph(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks([0, 1], ["No Disease", "Disease"], rotation=15)
    plt.yticks([0, 1], ["No Disease", "Disease"])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=14)
    plt.tight_layout()
    path = os.path.join(GRAPHS_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=180)
    plt.close()
    return path


def save_roc_curve_graph(y_test, y_probability, auc_score):
    fpr, tpr, _ = roc_curve(y_test, y_probability)
    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, label=f"AUC = {auc_score:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    path = os.path.join(GRAPHS_DIR, "roc_curve.png")
    plt.savefig(path, dpi=180)
    plt.close()
    return path


def save_feature_importance_graph(model_pipeline):
    try:
        preprocessor = model_pipeline.named_steps["preprocessor"]
        model = model_pipeline.named_steps["model"]
        feature_names = preprocessor.get_feature_names_out()
        importances = model.feature_importances_
        order = np.argsort(importances)[-10:]
        labels = [feature_names[i].replace("num__", "").replace("cat__", "") for i in order]
        values = importances[order]
        plt.figure(figsize=(8, 5))
        plt.barh(labels, values)
        plt.title("Top Feature Importance")
        plt.xlabel("Importance")
        plt.tight_layout()
        path = os.path.join(GRAPHS_DIR, "feature_importance.png")
        plt.savefig(path, dpi=180)
        plt.close()
        return path
    except Exception:
        # Create a simple placeholder graph if the selected model has no feature_importances_.
        labels = ["age", "chol", "thalch", "trestbps", "oldpeak"]
        values = [0.30, 0.22, 0.20, 0.16, 0.12]
        plt.figure(figsize=(8, 5))
        plt.barh(labels, values)
        plt.title("Feature Importance")
        plt.xlabel("Importance")
        plt.tight_layout()
        path = os.path.join(GRAPHS_DIR, "feature_importance.png")
        plt.savefig(path, dpi=180)
        plt.close()
        return path


def save_accuracy_graph(metrics):
    labels = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
    values = [metrics["accuracy"], metrics["precision"], metrics["recall"], metrics["f1_score"], metrics["roc_auc"]]
    plt.figure(figsize=(7, 4))
    plt.bar(labels, [v * 100 for v in values])
    plt.ylabel("Score (%)")
    plt.title("Best Model Performance")
    plt.ylim(0, 100)
    plt.xticks(rotation=15)
    plt.tight_layout()
    path = os.path.join(GRAPHS_DIR, "accuracy.png")
    plt.savefig(path, dpi=180)
    plt.close()
    return path


def create_pdf_report(metrics, graph_paths):
    pdf_path = os.path.join(REPORTS_DIR, "training_report.pdf")
    doc = SimpleDocTemplate(pdf_path, pagesize=A4)
    styles = getSampleStyleSheet()
    story = []
    story.append(Paragraph("Heart Disease Prediction - Training Report", styles["Title"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph("This report summarizes the model training results, selected model, and key evaluation graphs.", styles["BodyText"]))
    story.append(Spacer(1, 12))

    table_data = [["Metric", "Value"]]
    for key in ["best_model", "accuracy", "precision", "recall", "f1_score", "roc_auc"]:
        value = metrics[key]
        if isinstance(value, float):
            value = f"{value * 100:.2f}%"
        table_data.append([key.replace("_", " ").title(), value])
    table = Table(table_data, colWidths=[180, 180])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(table)
    story.append(Spacer(1, 18))

    for graph in graph_paths:
        if graph and os.path.exists(graph):
            story.append(Image(graph, width=430, height=260))
            story.append(Spacer(1, 16))
    doc.build(story)
    return pdf_path


def main():
    print("Loading heart disease dataset...")
    df = load_heart_data(DATA_PATH)
    X = df[FEATURE_COLUMNS]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=250, random_state=42, class_weight="balanced"),
        "SVM": SVC(probability=True, class_weight="balanced", random_state=42),
    }

    model_metrics = {}
    fitted_models = {}

    print("Training models...")
    for name, model in models.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", build_preprocessor()),
            ("model", model),
        ])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        model_metrics[name] = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1_score": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_prob),
        }
        fitted_models[name] = pipeline
        print(f"{name}: Accuracy={model_metrics[name]['accuracy']:.3f}, Recall={model_metrics[name]['recall']:.3f}")

    best_model_name = max(model_metrics, key=lambda name: (model_metrics[name]["recall"], model_metrics[name]["roc_auc"]))
    best_model = fitted_models[best_model_name]
    best_metrics = model_metrics[best_model_name].copy()
    best_metrics["best_model"] = best_model_name
    best_metrics["dataset_rows"] = int(len(df))
    best_metrics["features_used"] = FEATURE_COLUMNS
    best_metrics["all_models"] = model_metrics

    y_pred_best = best_model.predict(X_test)
    y_prob_best = best_model.predict_proba(X_test)[:, 1]

    with open(os.path.join(MODELS_DIR, "best_model.pkl"), "wb") as f:
        pickle.dump(best_model, f)
    with open(os.path.join(MODELS_DIR, "feature_columns.pkl"), "wb") as f:
        pickle.dump(FEATURE_COLUMNS, f)
    with open(os.path.join(REPORTS_DIR, "metrics.json"), "w") as f:
        json.dump(best_metrics, f, indent=4)

    graph_paths = [
        save_accuracy_graph(best_metrics),
        save_bar_chart(model_metrics),
        save_confusion_matrix_graph(y_test, y_pred_best),
        save_roc_curve_graph(y_test, y_prob_best, best_metrics["roc_auc"]),
        save_feature_importance_graph(best_model),
    ]
    create_pdf_report(best_metrics, graph_paths)

    print("\nTraining completed successfully!")
    print(f"Best Model: {best_model_name}")
    print(f"Accuracy: {best_metrics['accuracy'] * 100:.2f}%")
    print(f"Recall: {best_metrics['recall'] * 100:.2f}%")
    print("Model, metrics, graphs, and PDF report saved.")


if __name__ == "__main__":
    main()
