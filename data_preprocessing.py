"""
Step 3: Data Preparation
Adult Income Prediction - Data Preprocessing
Cleans data, handles missing values, encodes categorical features,
and splits into training/testing sets.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle
import os

DATA_PATH = "data/adult.csv"
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)


def load_data(path=DATA_PATH):
    """Load the Kaggle Adult Income dataset."""
    df = pd.read_csv(path)
    # Standardize column names (Kaggle version sometimes uses '.' instead of '-')
    df.columns = [c.strip().replace(".", "-").replace(" ", "-") for c in df.columns]
    print("Data loaded:", df.shape)
    print(df.columns.tolist())
    return df


def clean_data(df):
    """Handle missing values represented as '?' and drop duplicates."""
    df = df.copy()

    # Replace common missing-value placeholders with NaN
    df.replace(" ?", np.nan, inplace=True)
    df.replace("?", np.nan, inplace=True)

    # Strip whitespace from string columns
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()

    print("\nMissing values before handling:\n", df.isnull().sum()[df.isnull().sum() > 0])

    # Fill missing categorical values with the mode of that column
    for col in df.select_dtypes(include="object").columns:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])

    df.drop_duplicates(inplace=True)
    print("\nData shape after cleaning:", df.shape)
    return df


def encode_features(df, target_col="income"):
    """Label-encode categorical columns and the target."""
    df = df.copy()
    encoders = {}

    categorical_cols = df.select_dtypes(include="object").columns.tolist()
    if target_col in categorical_cols:
        categorical_cols.remove(target_col)

    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    # Encode target: <=50K -> 0, >50K -> 1
    target_le = LabelEncoder()
    df[target_col] = df[target_col].str.replace(".", "", regex=False).str.strip()
    df[target_col] = target_le.fit_transform(df[target_col])
    encoders[target_col] = target_le

    with open(f"{MODEL_DIR}/encoders.pkl", "wb") as f:
        pickle.dump(encoders, f)

    print("\nEncoded categorical columns:", categorical_cols)
    print("Target classes:", list(target_le.classes_))
    return df, encoders


def split_and_scale(df, target_col="income", test_size=0.2, random_state=42):
    """Split into train/test sets and scale numeric features."""
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    with open(f"{MODEL_DIR}/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    with open(f"{MODEL_DIR}/feature_columns.pkl", "wb") as f:
        pickle.dump(X.columns.tolist(), f)

    print("\nTrain shape:", X_train.shape, "Test shape:", X_test.shape)
    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns.tolist()


def preprocess_pipeline(path=DATA_PATH, target_col="income"):
    df = load_data(path)
    df = clean_data(df)
    df, encoders = encode_features(df, target_col)
    X_train, X_test, y_train, y_test, feature_cols = split_and_scale(df, target_col)
    return X_train, X_test, y_train, y_test, feature_cols, encoders


if __name__ == "__main__":
    preprocess_pipeline()
    print("\nPreprocessing complete. Artifacts saved in 'model/' folder.")
