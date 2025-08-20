import pandas as pd
from rdkit import Chem
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def get_input(smiles: str):
    """Convert SMILES string to RDKit molecule object."""
    mol = Chem.MolFromSmiles(smiles, sanitize=True)
    return mol

def load_csv(file_path: str, require_toxic_column: bool = False):
    """Load CSV, validate SMILES, and add Valid column."""
    try:
        df = pd.read_csv(file_path, dtype={'Toxic': str}, na_values=['', 'NA', 'NaN'])
        logging.info(f"Loaded CSV with {len(df)} rows from {file_path}")

        # Explicitly remove rows where SMILES is 'SMILES'
        if 'SMILES' in df['SMILES'].values:
            logging.warning("Removing rows where SMILES column contains 'SMILES'")
            df = df[df['SMILES'] != 'SMILES']

        # Ensure required columns exist
        required_columns = ['Name', 'SMILES']
        if require_toxic_column:
            required_columns.append('Toxic')
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            logging.error(f"Missing columns: {missing_columns}")
            raise ValueError(f"CSV must contain columns: {required_columns}")

        # Validate SMILES and add Valid column
        df['Valid'] = df['SMILES'].apply(lambda x: Chem.MolFromSmiles(x, sanitize=True) is not None if isinstance(x, str) else False)
        invalid_smiles = df[~df['Valid']]['SMILES'].tolist()
        if invalid_smiles:
            logging.warning(f"Invalid SMILES found: {invalid_smiles}")

        # Convert Toxic to numeric if present
        if 'Toxic' in df.columns:
            df['Toxic'] = pd.to_numeric(df['Toxic'], errors='coerce').fillna(0).astype(int)

        return df

    except Exception as e:
        logging.error(f"Error loading CSV {file_path}: {str(e)}")
        raise