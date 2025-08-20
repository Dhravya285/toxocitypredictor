from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import os
import tempfile
import logging
import time
from rdkit import Chem
from src.input_handler import load_csv
from src.feature_extraction import extract_features, extract_features_df
from src.model import load_model

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend-backend communication

# Configure logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get SMILES and Name from request
        data = request.get_json()
        smiles = data.get('smiles', '').strip()
        name = data.get('name', '').strip() or 'UserInput'
        logger.debug(f"Received SMILES: {smiles}, Name: {name}")

        if not smiles:
            logger.error("SMILES string is missing")
            return jsonify({'error': 'SMILES string is required'}), 400

        # Validate SMILES
        mol = Chem.MolFromSmiles(smiles, sanitize=True)
        if mol is None:
            logger.error(f"Invalid SMILES: {smiles}")
            return jsonify({'error': 'Invalid SMILES string'}), 400

        # Create temporary CSV
        temp_dir = tempfile.gettempdir()
        unique_id = f"{os.getpid()}_{int(time.time() * 1000)}"
        input_csv = os.path.join(temp_dir, f'temp_input_{unique_id}.csv')
        df = pd.DataFrame({
            'Name': [name],
            'SMILES': [smiles]
        })
        df.to_csv(input_csv, index=False)
        logger.debug(f"Temporary CSV created at {input_csv} with columns: {df.columns.tolist()}")

        # Validate input CSV
        input_df = load_csv(input_csv, require_toxic_column=False)
        if not input_df['Valid'].iloc[0]:
            os.remove(input_csv)
            logger.error("Invalid SMILES in CSV")
            return jsonify({'error': 'Invalid SMILES string in CSV'}), 400

        # Extract features
        features_df = extract_features_df(input_df[input_df['Valid']], include_assay_features=False)
        if features_df.empty:
            os.remove(input_csv)
            logger.error("No features extracted")
            return jsonify({'error': 'No features extracted'}), 500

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

        # Prepare output DataFrame
        output_df = pd.DataFrame({
            'Name': input_df[input_df['Valid']]['Name'],
            'SMILES': input_df[input_df['Valid']]['SMILES'],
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
        logger.info(f"Predictions saved to {output_csv}")

        # Extract molecular features
        features = extract_features(mol, include_common_name=True, assay_data={})

        os.remove(input_csv)  # Clean up
        logger.debug("Prediction successful, returning results")
        return jsonify({
            'predictions': output_df.to_dict(orient='records'),
            'features': pd.DataFrame([features]).to_dict(orient='records')
        })

    except Exception as e:
        if 'input_csv' in locals() and os.path.exists(input_csv):
            os.remove(input_csv)
        logger.error(f"Unexpected error: {str(e)}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)