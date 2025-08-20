Chemical Toxicity Predictor
Overview
A machine learning tool to predict chemical toxicity, exposure route, and LD50 from SMILES strings using RDKit, scikit-learn, XGBoost, and Flask.
Prerequisites

Python 3.8+
Install dependencies:pip install rdkit pandas numpy scikit-learn xgboost imblearn pubchempy flask flask-cors
pip install rdkit scikit-learn --upgrade



Installation

Clone repository:git clone <repository-url>
cd chemical-toxicity-predictor


Install dependencies:pip install -r requirements.txt


Clean dataset (data/tox21_combined.csv):import pandas as pd
df = pd.read_csv("data/tox21_combined.csv")
if 'SMILES' in df['SMILES'].values:
    df = df[df['SMILES'] != 'SMILES']
    df.to_csv("data/tox21_combined_cleaned.csv", index=False)



Project Structure
chemical-toxicity-predictor/
├── data/
│   ├── tox21_combined.csv
│   └── predictions.csv
├── models/
│   ├── toxicity_model.pkl
│   ├── route_model.pkl
│   ├── ld50_model.pkl
│   └── scaler.pkl
├── src/
│   ├── input_handler.py
│   ├── feature_extraction.py
│   ├── model.py
│   └── pipeline.py
├── server.py
├── train.py
└── README.md

Usage
Train Models

Place tox21_combined.csv (or cleaned version) in data/.
Run:python train.py

Models and scaler are saved to models/.

Make Predictions

Start Flask server:python server.py


Send POST request:curl -X POST http://localhost:5000/predict -H "Content-Type: application/json" -d '{"smiles": "CCO", "name": "Ethanol"}'

Predictions saved to data/predictions.csv.

Run Pipeline
Process a CSV:
python pipeline.py data/input.csv

Troubleshooting

Feature Mismatch: Re-train models after code updates.
RDKit Warning: Ensure rdkit is updated and feature_extraction.py uses MorganGenerator.
LogisticRegression Warning: Update scikit-learn and check model.py.
