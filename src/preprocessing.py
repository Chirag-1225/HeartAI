import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "target"
ORIGINAL_TARGET_COLUMN = "num"

NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalch", "oldpeak", "ca"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FORM_FIELDS = {
    "age": {"label": "Age", "type": "number", "default": 52},
    "sex": {"label": "Sex", "type": "select", "default": "Male", "options": ["Male", "Female"]},
    "cp": {"label": "Chest Pain Type", "type": "select", "default": "asymptomatic", "options": ["typical angina", "atypical angina", "non-anginal", "asymptomatic"]},
    "trestbps": {"label": "Resting Blood Pressure", "type": "number", "default": 130},
    "chol": {"label": "Cholesterol", "type": "number", "default": 240},
    "fbs": {"label": "Fasting Blood Sugar > 120", "type": "select", "default": "False", "options": ["True", "False"]},
    "restecg": {"label": "Resting ECG", "type": "select", "default": "normal", "options": ["normal", "st-t abnormality", "lv hypertrophy"]},
    "thalch": {"label": "Maximum Heart Rate", "type": "number", "default": 150},
    "exang": {"label": "Exercise Angina", "type": "select", "default": "False", "options": ["True", "False"]},
    "oldpeak": {"label": "Oldpeak", "type": "number", "step": "0.1", "default": 1.0},
    "slope": {"label": "ST Slope", "type": "select", "default": "flat", "options": ["upsloping", "flat", "downsloping"]},
    "ca": {"label": "Major Vessels", "type": "number", "default": 0},
    "thal": {"label": "Thalassemia", "type": "select", "default": "normal", "options": ["normal", "fixed defect", "reversable defect"]},
}


def load_heart_data(csv_path="data/heart.csv"):
    df = pd.read_csv(csv_path)
    df = df.copy()
    df = df.drop(columns=["id", "dataset"], errors="ignore")
    if ORIGINAL_TARGET_COLUMN not in df.columns:
        raise ValueError("Dataset must contain a 'num' target column.")
    df[TARGET_COLUMN] = (pd.to_numeric(df[ORIGINAL_TARGET_COLUMN], errors="coerce").fillna(0) > 0).astype(int)
    df = df.drop(columns=[ORIGINAL_TARGET_COLUMN], errors="ignore")
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("object")
    return df


def build_preprocessor():
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(transformers=[
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def make_input_dataframe(input_data):
    row = {}
    for col in FEATURE_COLUMNS:
        value = input_data.get(col, FORM_FIELDS[col]["default"])
        if col in NUMERIC_FEATURES:
            row[col] = float(value)
        else:
            row[col] = str(value)
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)
