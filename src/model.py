import os
import joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor
from src.input_handler import load_csv
from src.feature_extraction import extract_features_df
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

MODEL_PATH_TOXICITY = os.path.join("models", "toxicity_model.pkl")
MODEL_PATH_ROUTE = os.path.join("models", "route_model.pkl")
MODEL_PATH_LD50 = os.path.join("models", "ld50_model.pkl")

def prepare_dataset(file_path: str):
    """Load tox21 dataset, extract features, and return X, y for toxicity, route, and LD50."""
    logging.info("Preparing dataset")
    df = load_csv(file_path, require_toxic_column=True)
    df = df[df["Valid"]]
    logging.info(f"Valid molecules: {len(df)}")
    logging.info(f"Original class distribution: {df['Toxic'].value_counts().to_dict()}")

    # Extract features without assay features to match inference
    X = extract_features_df(df, include_assay_features=False)
    logging.info(f"Training features: {X.columns.tolist()}")

    y_toxicity = df["Toxic"]
    y_route = df["Route"].fillna("Oral")
    
    # Exclude rows with missing LD50 values
    valid_ld50 = ~df["LD50"].isna()
    y_ld50 = df["LD50"][valid_ld50]
    X_ld50 = X[valid_ld50]

    return X, y_toxicity, y_route, y_ld50, X_ld50

def train_model(file_path: str):
    """Train models for toxicity, exposure route, and LD50."""
    logging.info("Starting model training")
    X, y_toxicity, y_route, y_ld50, X_ld50 = prepare_dataset(file_path)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    X_ld50_scaled = scaler.transform(X_ld50)
    X_ld50_scaled = pd.DataFrame(X_ld50_scaled, columns=X_ld50.columns, index=X_ld50.index)

    # Split data
    X_train, X_test, y_tox_train, y_tox_test, y_route_train, y_route_test = train_test_split(
        X_scaled, y_toxicity, y_route, test_size=0.1, random_state=42, stratify=y_toxicity
    )
    X_ld50_train, X_ld50_test, y_ld50_train, y_ld50_test = train_test_split(
        X_ld50_scaled, y_ld50, test_size=0.1, random_state=42
    )

    # Check for minority class presence
    logging.info(f"Training class distribution: {pd.Series(y_tox_train).value_counts().to_dict()}")
    if 0 not in pd.Series(y_tox_train).value_counts():
        logging.warning("No non-toxic samples in training set. Adjusting split.")
        X_train, X_test, y_tox_train, y_tox_test = train_test_split(
            X_scaled, y_toxicity, test_size=0.05, random_state=42
        )
        logging.info(f"New training class distribution: {pd.Series(y_tox_train).value_counts().to_dict()}")

    # Train toxicity model with class weighting
    scale_pos_weight = len(y_tox_train[y_tox_train == 0]) / len(y_tox_train[y_tox_train == 1]) if len(y_tox_train[y_tox_train == 1]) > 0 else 1
    tox_model = XGBClassifier(n_estimators=500, max_depth=5, learning_rate=0.05, random_state=42, scale_pos_weight=scale_pos_weight)
    tox_model.fit(X_train, y_tox_train)
    y_tox_pred = tox_model.predict(X_test)
    logging.info("=== Toxicity Model Evaluation ===")
    print(classification_report(y_tox_test, y_tox_pred))
    try:
        scores = cross_val_score(tox_model, X_scaled, y_toxicity, cv=5, scoring='f1_macro', error_score='raise')
        logging.info(f"Cross-validation F1-macro scores: {scores.mean():.2f} (+/- {scores.std() * 2:.2f})")
    except Exception as e:
        logging.error(f"Cross-validation failed: {str(e)}")
        print(f"Cross-validation failed: {str(e)}")

    # Log feature importance
    feature_importance = pd.DataFrame({
        'Feature': X_train.columns,
        'Importance': tox_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    logging.info(f"Feature importance:\n{feature_importance.head(10)}")

    # Train route model
    route_model = LogisticRegression(max_iter=2000, random_state=42)  # Removed multi_class
    route_model.fit(X_train, y_route_train)
    y_route_pred = route_model.predict(X_test)
    logging.info("=== Exposure Route Model Evaluation ===")
    print(classification_report(y_route_test, y_route_pred))

    # Train LD50 model
    ld50_model = XGBRegressor(random_state=42)
    ld50_model.fit(X_ld50_train, y_ld50_train)
    y_ld50_pred = ld50_model.predict(X_ld50_test)
    logging.info("=== LD50 Model Evaluation ===")
    print(f"Mean Absolute Error: {np.mean(np.abs(y_ld50_test - y_ld50_pred)):.2f} mg/kg")

    # Save scaler and models
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, os.path.join("models", "scaler.pkl"))
    joblib.dump(tox_model, MODEL_PATH_TOXICITY)
    joblib.dump(route_model, MODEL_PATH_ROUTE)
    joblib.dump(ld50_model, MODEL_PATH_LD50)
    logging.info(f"Scaler and models saved to models/scaler.pkl, {MODEL_PATH_TOXICITY}, {MODEL_PATH_ROUTE}, {MODEL_PATH_LD50}")

def load_model(model_type="toxicity"):
    """Load trained model."""
    model_paths = {
        "toxicity": MODEL_PATH_TOXICITY,
        "route": MODEL_PATH_ROUTE,
        "ld50": MODEL_PATH_LD50,
        "scaler": os.path.join("models", "scaler.pkl")
    }
    path = model_paths[model_type]
    if not os.path.exists(path):
        raise FileNotFoundError(f"Trained {model_type} model not found. Run train_model() first.")
    return joblib.load(path)