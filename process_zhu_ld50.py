import pandas as pd
from rdkit import Chem
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def process_zhu_ld50(train_file, test_file, valid_file, output_csv, max_rows=None):
    """Process Zhu LD50 datasets into Name, SMILES, Toxic, LD50, Route CSV."""
    logging.info("Loading Zhu datasets")
    try:
        df_train = pd.read_csv(train_file)
        df_test = pd.read_csv(test_file)
        df_valid = pd.read_csv(valid_file)
        df = pd.concat([df_train, df_test, df_valid], ignore_index=True)
    except Exception as e:
        logging.error(f"Failed to load CSV files: {e}")
        return

    logging.info(f"Loaded {len(df)} compounds")
    logging.info(f"Columns: {df.columns.tolist()}")

    # Rename columns
    df = df.rename(columns={'Drug_ID': 'Name', 'Drug': 'SMILES', 'Y': 'logLD50'})
    logging.info(f"After renaming: {df.columns.tolist()}")

    # Convert logLD50 to LD50 (mg/kg)
    df['LD50'] = df['logLD50'].apply(lambda x: 10 ** x if pd.notna(x) else np.nan)
    df = df.drop('logLD50', axis=1)
    logging.info(f"After LD50 conversion: {len(df)} compounds")

    # Derive Toxic label (1 if LD50 < 2000 mg/kg, else 0)
    df['Toxic'] = df['LD50'].apply(lambda x: 1 if pd.notna(x) and x < 2000 else 0)
    logging.info(f"Toxic value counts: {df['Toxic'].value_counts().to_dict()}")

    # Assign random routes
    logging.info("Assigning random routes (Oral, Inhalation, Dermal)")
    np.random.seed(42)  # For reproducibility
    df['Route'] = np.random.choice(['Oral', 'Inhalation', 'Dermal'], size=len(df))

    # Validate SMILES
    df['Mol'] = df['SMILES'].apply(lambda x: Chem.MolFromSmiles(x, sanitize=True) if isinstance(x, str) else None)
    invalid_smiles = df[df['Mol'].isnull()]['SMILES'].tolist()
    if invalid_smiles:
        logging.warning(f"Invalid SMILES: {invalid_smiles}")
    df = df[df['Mol'].notnull()]
    df = df.drop('Mol', axis=1)
    logging.info(f"Filtered to {len(df)} compounds with valid SMILES")

    # Ensure Name column exists
    if 'Name' not in df.columns:
        logging.warning("Name column missing, creating from index")
        df['Name'] = 'Compound_' + df.index.astype(str)
    else:
        # Fill missing Names safely
        df['Name'] = df['Name'].apply(lambda x: x if pd.notna(x) and isinstance(x, str) else 'Compound_' + str(df.index[df['Name'].isna()]))
        logging.info(f"Name column filled: {df['Name'].isna().sum()} missing values")

    # Select required columns
    required_columns = ['Name', 'SMILES', 'Toxic', 'LD50', 'Route']
    df = df[required_columns]
    logging.info(f"Final columns: {df.columns.tolist()}")

    # Save CSV
    if max_rows:
        df = df.head(max_rows)
    if df.empty:
        logging.error("No valid compounds after filtering. Cannot save CSV.")
        return
    df.to_csv(output_csv, index=False)
    logging.info(f"Saved {len(df)} compounds to {output_csv}")

if __name__ == "__main__":
    train_file = 'data/LD50_Zhu_train.csv'
    test_file = 'data/LD50_Zhu_test.csv'
    valid_file = 'data/LD50_Zhu_valid.csv'
    output_csv = 'data/tox21.csv'
    process_zhu_ld50(train_file, test_file, valid_file, output_csv, max_rows=200)