"""
Steps 6-7: Test and Evaluate Models
Adult Income Prediction - Evaluation on unseen test data
"""

import pickle
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, classification_report
)

MODEL_DIR = "model"


def load_artifact(name):
    with open(f"{MODEL_DIR}/{name}", "rb") as f:
        return pickle.load(f)


def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n===== {model_name} =====")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["<=50K", ">50K"])
    disp.plot(cmap="Blues")
    plt.title(f"{model_name} - Confusion Matrix")
    plt.savefig(f"screenshots/{model_name.replace(' ', '_').lower()}_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


if __name__ == "__main__":
    X_test, y_test = load_artifact("test_data.pkl")

    lr_model = load_artifact("logistic_regression_model.pkl")
    knn_model = load_artifact("knn_model.pkl")

    lr_results = evaluate_model(lr_model, X_test, y_test, "Logistic Regression")
    knn_results = evaluate_model(knn_model, X_test, y_test, "KNN")

    print("\n===== Model Comparison =====")
    print(f"{'Metric':<12}{'Logistic Regression':<22}{'KNN':<10}")
    for metric in ["accuracy", "precision", "recall", "f1"]:
        print(f"{metric:<12}{lr_results[metric]:<22.4f}{knn_results[metric]:<10.4f}")
