import pandas as pd
from sklearn.metrics import classification_report, mean_absolute_error, mean_squared_error
import numpy as np

def evaluate_predictions(predictions_file, ground_truth_file):
    """Evaluate predictions against ground truth data."""
    # Load predictions and ground truth
    try:
        pred_df = pd.read_csv(predictions_file)
        true_df = pd.read_csv(ground_truth_file)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    # Merge on SMILES to align predictions with ground truth
    merged_df = pd.merge(
        pred_df[['SMILES', 'Toxicity', 'Route', 'LD50']],
        true_df[['SMILES', 'Toxic', 'Route', 'LD50']],
        on='SMILES',
        how='inner'
    )
    
    if merged_df.empty:
        print("Error: No matching SMILES found between predictions and ground truth.")
        return

    print(f"Number of matched compounds: {len(merged_df)}")

    # Convert Toxicity (High/Low) to binary (1/0) for comparison
    merged_df['Predicted_Toxicity'] = merged_df['Toxicity'].map({'High': 1, 'Low': 0})

    # Evaluate Toxicity (classification)
    print("\n=== Toxicity Evaluation ===")
    print(classification_report(merged_df['Toxic'], merged_df['Predicted_Toxicity'], target_names=['Low', 'High']))

    # Evaluate Route (classification)
    print("\n=== Route Evaluation ===")
    print("Note: Routes are randomly assigned, so expect lower performance.")
    print(classification_report(merged_df['Route_x'], merged_df['Route_y'].str.replace(' risk', '')))

    # Evaluate LD50 (regression)
    print("\n=== LD50 Evaluation ===")
    mae = mean_absolute_error(merged_df['LD50_x'], merged_df['LD50_y'])
    rmse = np.sqrt(mean_squared_error(merged_df['LD50_x'], merged_df['LD50_y']))
    print(f"Mean Absolute Error (MAE): {mae:.2f} mg/kg")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f} mg/kg")

    # Qualitative check: Consistency between Toxicity and LD50
    print("\n=== Qualitative Consistency Check ===")
    inconsistent = merged_df[
        ((merged_df['Predicted_Toxicity'] == 1) & (merged_df['LD50_y'] >= 2000)) |
        ((merged_df['Predicted_Toxicity'] == 0) & (merged_df['LD50_y'] < 2000))
    ]
    if not inconsistent.empty:
        print(f"Warning: Found {len(inconsistent)} inconsistent predictions (Toxicity vs. LD50):")
        print(inconsistent[['SMILES', 'Toxicity', 'LD50_y', 'Toxic']])
    else:
        print("All predictions are consistent with LD50 thresholds.")

if __name__ == "__main__":
    predictions_file = 'data/predictions.csv'
    ground_truth_file = 'data/tox21_combined.csv'
    evaluate_predictions(predictions_file, ground_truth_file)