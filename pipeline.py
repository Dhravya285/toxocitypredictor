import pandas as pd
import os
from src.input_handler import load_csv
from src.feature_extraction import extract_features_df
from src.model import load_model
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def run_pipeline(input_csv):
    """Process input CSV and generate toxicity predictions."""
    try:
        # Load and validate input CSV
        df = load_csv(input_csv, require_toxic_column=False)
        if df.empty or not df['Valid'].any():
            logging.error("No valid molecules in input CSV")
            return False

        # Extract features
        features_df = extract_features_df(df[df['Valid']], include_assay_features=False)
        if features_df.empty:
            logging.error("No features extracted")
            return False

        # Scale features
        scaler = load_model('scaler')
        features_scaled = scaler.transform(features_df)
        features_scaled = pd.DataFrame(features_scaled, columns=features_df.columns)

        # Load models
        tox_model = load_model('toxicity')
        route_model = load_model('route')
        ld50_model = load_model('ld50')

        # Make predictions
        toxicity_pred = tox_model.predict(features_scaled)
        route_pred = route_model.predict(features_scaled)
        ld50_pred = ld50_model.predict(features_scaled)

        # Debug feature values and predictions
        logging.info(f"Features for prediction:\n{features_df}")
        logging.info(f"Toxicity predictions: {toxicity_pred}")
        logging.info(f"Route predictions: {route_pred}")
        logging.info(f"LD50 predictions: {ld50_pred}")

        # Log feature importance for toxicity model
        if hasattr(tox_model, 'feature_importances_'):
            feature_importance = pd.DataFrame({
                'Feature': features_df.columns,
                'Importance': tox_model.feature_importances_
            }).sort_values('Importance', ascending=False)
            logging.info(f"Feature importance:\n{feature_importance.head(10)}")

        # Prepare output DataFrame
        output_df = pd.DataFrame({
            'Name': df[df['Valid']]['Name'],
            'SMILES': df[df['Valid']]['SMILES'],
            'Toxic': toxicity_pred,
            'CommonName': features_df.get('CommonName', ['Unknown'] * len(features_df)),
            'Toxicity': ['High' if t else 'Low' for t in toxicity_pred],
            'Route': route_pred,
            'LD50': ld50_pred,
            'Risk_Interpretation': [
                f"☠️ Highly toxic, avoid exposure. {'High' if ld50 < 300 else 'Moderate' if ld50 < 2000 else 'Low'} acute toxicity."
                if t else "✅ Relatively safe in normal use. Low acute toxicity."
                for t, ld50 in zip(toxicity_pred, ld50_pred)
            ]
        })

        # Save predictions
        output_csv = os.path.join('data', 'predictions.csv')
        os.makedirs('data', exist_ok=True)
        output_df.to_csv(output_csv, index=False)
        logging.info(f"Predictions saved to {output_csv}")
        return True

    except Exception as e:
        logging.error(f"Pipeline error: {str(e)}")
        return False

if __name__ == '__main__':
    import sys
    if len(sys.argv) != 2:
        print("Usage: python pipeline.py <input_csv>")
        sys.exit(1)
    input_csv = sys.argv[1]
    success = run_pipeline(input_csv)
    sys.exit(0 if success else 1)