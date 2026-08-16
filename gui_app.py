"""
Steps 8-10: Tkinter GUI
Adult Income Prediction - GUI connected to trained models
Enter sample values and get a live prediction (<=50K or >50K).
"""

import tkinter as tk
from tkinter import ttk, messagebox
import pickle
import numpy as np

MODEL_DIR = "model"


def load_artifact(name):
    with open(f"{MODEL_DIR}/{name}", "rb") as f:
        return pickle.load(f)


class IncomePredictionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Adult Income Prediction")
        self.root.geometry("480x680")
        self.root.resizable(False, False)

        # Load trained artifacts
        try:
            self.lr_model = load_artifact("logistic_regression_model.pkl")
            self.knn_model = load_artifact("knn_model.pkl")
            self.scaler = load_artifact("scaler.pkl")
            self.encoders = load_artifact("encoders.pkl")
            self.feature_cols = load_artifact("feature_columns.pkl")
        except FileNotFoundError:
            messagebox.showerror(
                "Model Not Found",
                "Trained model files were not found.\nRun train_models.py first."
            )
            root.destroy()
            return

        self.entries = {}
        self.build_form()

    def build_form(self):
        title = tk.Label(self.root, text="Adult Income Prediction",
                          font=("Arial", 16, "bold"))
        title.pack(pady=10)

        form_frame = tk.Frame(self.root)
        form_frame.pack(padx=20, fill="x")

        # Numeric fields
        numeric_fields = ["age", "fnlwgt", "education-num", "capital-gain",
                           "capital-loss", "hours-per-week"]
        # Categorical fields (must match encoders learned during training)
        categorical_fields = ["workclass", "education", "marital-status",
                               "occupation", "relationship", "race", "sex",
                               "native-country"]

        row = 0
        for field in self.feature_cols:
            label = tk.Label(form_frame, text=field.replace("-", " ").title() + ":",
                              anchor="w", width=16)
            label.grid(row=row, column=0, sticky="w", pady=4)

            if field in categorical_fields and field in self.encoders:
                values = list(self.encoders[field].classes_)
                var = tk.StringVar(value=values[0])
                widget = ttk.Combobox(form_frame, textvariable=var, values=values,
                                       state="readonly", width=25)
                widget.grid(row=row, column=1, pady=4)
                self.entries[field] = ("categorical", var)
            else:
                var = tk.StringVar(value="0")
                widget = tk.Entry(form_frame, textvariable=var, width=28)
                widget.grid(row=row, column=1, pady=4)
                self.entries[field] = ("numeric", var)

            row += 1

        # Model choice
        model_label = tk.Label(form_frame, text="Model:", anchor="w", width=16)
        model_label.grid(row=row, column=0, sticky="w", pady=8)
        self.model_choice = tk.StringVar(value="Logistic Regression")
        model_box = ttk.Combobox(form_frame, textvariable=self.model_choice,
                                  values=["Logistic Regression", "KNN"],
                                  state="readonly", width=25)
        model_box.grid(row=row, column=1, pady=8)

        predict_btn = tk.Button(self.root, text="Predict Income", bg="#2c7be5",
                                 fg="white", font=("Arial", 12, "bold"),
                                 command=self.predict)
        predict_btn.pack(pady=15)

        self.result_label = tk.Label(self.root, text="Prediction result will appear here",
                                      font=("Arial", 13, "bold"), fg="#333")
        self.result_label.pack(pady=10)

    def predict(self):
        try:
            row_values = []
            for field in self.feature_cols:
                kind, var = self.entries[field]
                if kind == "categorical":
                    encoded_val = self.encoders[field].transform([var.get()])[0]
                    row_values.append(encoded_val)
                else:
                    row_values.append(float(var.get()))

            X_input = np.array(row_values).reshape(1, -1)
            X_scaled = self.scaler.transform(X_input)

            model = self.lr_model if self.model_choice.get() == "Logistic Regression" else self.knn_model
            pred = model.predict(X_scaled)[0]
            proba = model.predict_proba(X_scaled)[0]

            target_encoder = self.encoders["income"]
            label = target_encoder.inverse_transform([pred])[0]
            confidence = proba[pred] * 100

            self.result_label.config(
                text=f"Predicted Income: {label}\nConfidence: {confidence:.1f}%",
                fg="#0a7a2f" if pred == 1 else "#b3261e"
            )
        except Exception as e:
            messagebox.showerror("Input Error", f"Please check your inputs.\n\n{e}")


if __name__ == "__main__":
    root = tk.Tk()
    app = IncomePredictionApp(root)
    root.mainloop()
