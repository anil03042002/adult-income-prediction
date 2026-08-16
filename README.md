# Adult Income Prediction using Logistic Regression and KNN

**Name:** [Anil Kumar]

## Project Title
Adult Income Prediction using Logistic Regression and KNN

## Dataset
- **Name:** Adult Census Income Dataset
- **Source:** Kaggle (https://www.kaggle.com/datasets/uciml/adult-census-income)
- **Description:** Predicts whether a person's annual income exceeds $50K based on
  census attributes such as age, education, occupation, hours worked per week, etc.

## Models Used
1. **Logistic Regression** — binary classifier for income (<=50K vs >50K)
2. **K-Nearest Neighbors (KNN)** — k=5, binary classifier for comparison

## Steps Followed
1. Loaded the Kaggle Adult Income dataset (`data/adult.csv`).
2. Cleaned the data — replaced `?` placeholders with NaN, filled missing
   categorical values with the column mode, removed duplicates.
3. Encoded all categorical columns (workclass, education, marital-status,
   occupation, relationship, race, sex, native-country) using LabelEncoder.
4. Split data into 80% training / 20% testing (stratified on target).
5. Scaled numeric features using StandardScaler.
6. Trained a Logistic Regression model and a KNN (k=5) model on the training set.
7. Evaluated both models on the unseen test set using accuracy, precision,
   recall, F1-score, and confusion matrix.
8. Built a Tkinter GUI allowing manual input of all features.
9. Connected both trained models to the GUI, with a dropdown to switch
   between Logistic Regression and KNN.
10. GUI displays the predicted income class and confidence score.
11. Saved trained models (`logistic_regression_model.pkl`, `knn_model.pkl`),
    the scaler, and the encoders to the `model/` folder.

## How to Run
```bash
# 1. Install dependencies
pip install pandas numpy scikit-learn matplotlib

# 2. Place the Kaggle dataset at data/adult.csv

# 3. Preprocess data, train models, and evaluate
python data_preprocessing.py
python train_models.py
python evaluate_models.py

# 4. Launch the GUI
python gui_app.py
```

## Results
| Metric    | Logistic Regression | KNN |
|-----------|----------------------|-----|
| Accuracy  | [FILL IN]            | [FILL IN] |
| Precision | [FILL IN]            | [FILL IN] |
| Recall    | [FILL IN]            | [FILL IN] |
| F1 Score  | [FILL IN]            | [FILL IN] |

## Output Screenshots
See the `screenshots/` folder:
- `logistic_regression_confusion_matrix.png`
- `knn_confusion_matrix.png`
- GUI prediction screenshot (add after running `gui_app.py` on your machine)

## Project Structure
```
adult-income-prediction/
├── data/adult.csv
├── model/
│   ├── logistic_regression_model.pkl
│   ├── knn_model.pkl
│   ├── scaler.pkl
│   ├── encoders.pkl
│   └── feature_columns.pkl
├── screenshots/
├── data_preprocessing.py
├── train_models.py
├── evaluate_models.py
├── gui_app.py
└── README.md
```
