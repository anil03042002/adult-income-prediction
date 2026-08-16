"""
Steps 4-5: Build and Train Models
Adult Income Prediction - Logistic Regression and KNN
"""

import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from data_preprocessing import preprocess_pipeline

MODEL_DIR = "model"


def train_logistic_regression(X_train, y_train):
    print("\nTraining Logistic Regression...")
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    with open(f"{MODEL_DIR}/logistic_regression_model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("Logistic Regression model saved.")
    return model


def train_knn(X_train, y_train, n_neighbors=5):
    print("\nTraining KNN (k=%d)..." % n_neighbors)
    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(X_train, y_train)
    with open(f"{MODEL_DIR}/knn_model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("KNN model saved.")
    return model


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, feature_cols, encoders = preprocess_pipeline()

    lr_model = train_logistic_regression(X_train, y_train)
    knn_model = train_knn(X_train, y_train, n_neighbors=5)

    # Save test data for evaluation step
    with open(f"{MODEL_DIR}/test_data.pkl", "wb") as f:
        pickle.dump((X_test, y_test), f)

    print("\nAll models trained and saved successfully.")
