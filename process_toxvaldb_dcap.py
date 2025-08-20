import pandas as pd
from rdkit import Chem
import pubchempy as pcp
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def process_toxvaldb_dcap(xlsx_file, output_csv, max_rows=None):
    """Process ToxValDB EPA DCAP Excel file into Name, SMILES, Toxic, LD50, Route CSV."""
    logging.info(f"Loading Excel file: {xlsx_file}")
    try:
        df = pd.read_excel(xlsx_file, engine='openpyxl')
    except Exception as e:
        logging.error(f"Failed to load Excel: {e}")
        return

    logging.info(f"Loaded {len(df)} compounds")
    logging.info(f"Columns in dataset: {df.columns.tolist()}")

    # Filter out qc_status == 'fail'
    if 'QC_STATUS' in df.columns:
        initial_len = len(df)
        df = df[df['QC_STATUS'].str.lower() != 'fail']
        logging.info(f"Filtered to {len(df)} compounds with valid QC_STATUS (removed {initial_len - len(df)} failed)")

    # Filter for LD50 data first
    if 'TOXVAL_TYPE' in df.columns and 'TOXVAL_UNITS' in df.columns:
        df = df[(df['TOXVAL_TYPE'].str.contains('LD50', case=False, na=False)) & 
                (df['TOXVAL_UNITS'].str.contains('mg/kg', case=False, na=False))]
        logging.info(f"Filtered to {len(df)} compounds with LD50 in mg/kg")
    else:
        logging.warning("No TOXVAL_TYPE or TOXVAL_UNITS columns found.")

    # Rename columns
    column_mapping = {
        'NAME': 'Name',
        'DTXSID': 'Name',
        'CASRN': 'CASRN',
        'TOXVAL_NUMERIC': 'LD50',
        'EXPOSURE_ROUTE': 'Route',
    }
    df = df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})

    # Ensure Name column
    if 'Name' not in df.columns:
        if 'DTXSID' in df.columns:
            df['Name'] = df['DTXSID']
        elif 'CASRN' in df.columns:
            df['Name'] = df['CASRN']
        else:
            df['Name'] = 'Compound_' + df.index.astype(str)
        logging.info("Created 'Name' column using fallback")

    # Fetch SMILES using CASRN or DTXSID
    logging.info("Fetching SMILES from PubChem")
    df['SMILES'] = None
    for idx, row in df.iterrows():
        try:
            identifier = row.get('CASRN') or row.get('DTXSID')
            if isinstance(identifier, str):
                identifier = identifier.strip()  # Clean whitespace
                compounds = pcp.get_compounds(identifier, 'name', timeout=15)
                if compounds and hasattr(compounds[0], 'canonical_smiles'):
                    df.at[idx, 'SMILES'] = compounds[0].canonical_smiles
                else:
                    logging.warning(f"No SMILES found for {identifier}")
        except Exception as e:
            logging.warning(f"Failed to fetch SMILES for {identifier}: {e}")

    # Fetch LD50/Route if missing
    if 'LD50' not in df.columns or df['LD50'].isnull().all():
        logging.warning("No valid LD50 data. Using PubChem API for LD50.")
        df['LD50'] = 2000  # Default
        df['Route'] = 'Oral'  # Default
        for idx, row in df[df['SMILES'].notnull()].iterrows():
            try:
                compounds = pcp.get_compounds(row['SMILES'], 'smiles', timeout=15)
                if compounds and hasattr(compounds[0], 'ld50'):
                    df.at[idx, 'LD50'] = float(compounds[0].ld50) if compounds[0].ld50 else 2000
                    df.at[idx, 'Route'] = compounds[0].route if hasattr(compounds[0], 'route') else 'Oral'
            except Exception as e:
                logging.warning(f"Failed to fetch LD50 for SMILES {row['SMILES']}: {e}")

    # Derive Toxic label
    if 'LD50' in df.columns and not df['LD50'].isnull().all():
        df['Toxic'] = (df['LD50'] < 2000).astype(int)
    else:
        df['Toxic'] = 0
        logging.warning("No valid LD50 data. Setting Toxic to 0.")

    # Select required columns
    required_columns = ['Name', 'SMILES', 'Toxic']
    if 'LD50' in df.columns:
        required_columns.append('LD50')
    if 'Route' in df.columns:
        required_columns.append('Route')
    df = df[required_columns]

    # Validate SMILES
    df['Mol'] = df['SMILES'].apply(lambda x: Chem.MolFromSmiles(x, sanitize=True) if isinstance(x, str) else None)
    invalid_smiles = df[df['Mol'].isnull()]['SMILES'].tolist()
    if invalid_smiles:
        logging.warning(f"Invalid SMILES: {invalid_smiles}")
    df = df[df['Mol'].notnull()]
    df = df.drop('Mol', axis=1)
    logging.info(f"Filtered to {len(df)} compounds with valid SMILES")

   

    # Save CSV
    if max_rows:
        df = df.head(max_rows)
    if df.empty:
        logging.error("No valid compounds after filtering. Cannot save CSV.")
        return
    df.to_csv(output_csv, index=False)
    logging.info(f"Saved {len(df)} compounds to {output_csv}")

if __name__ == "__main__":
    xlsx_file = 'data/toxval_all_res_toxval_v96_2_EPA DCAP.xlsx'
    output_csv = 'data/tox21.csv'
    process_toxvaldb_dcap(xlsx_file, output_csv, max_rows=200)