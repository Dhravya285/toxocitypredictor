import pandas as pd
from rdkit import Chem
from rdkit.Chem import PandasTools
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def process_tox21(sdf_file, zhu_csv, output_csv, assay_columns=None, max_rows=None):
    """Process Tox21 SDF file and merge with Zhu dataset."""
    # Define all possible assay columns
    if assay_columns is None:
        assay_columns = [
            'NR-AhR', 'NR-AR', 'NR-AR-LBD', 'NR-Aromatase', 'NR-ER', 'NR-ER-LBD',
            'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53'
        ]

    # Load Tox21 SDF
    logging.info(f"Loading SDF file: {sdf_file}")
    try:
        sdf_df = PandasTools.LoadSDF(
            sdf_file,
            smilesName='SMILES',
            molColName='Mol',
            includeFingerprints=False,
            embedProps=True,
            removeHs=True,
            strictParsing=True
        )
    except Exception as e:
        logging.error(f"Failed to load SDF: {e}")
        return

    logging.info(f"Loaded {len(sdf_df)} compounds from SDF")

    # Validate SMILES and filter invalid molecules
    sdf_df['Mol'] = sdf_df['Mol'].apply(
        lambda x: x if x and Chem.MolToSmiles(x, isomericSmiles=True) else None
    )
    invalid_smiles = sdf_df[sdf_df['Mol'].isnull()]['SMILES'].tolist()
    if invalid_smiles:
        logging.warning(f"Invalid SMILES in SDF: {len(invalid_smiles)} compounds")
    sdf_df = sdf_df[sdf_df['Mol'].notnull()]
    logging.info(f"Filtered to {len(sdf_df)} compounds with valid SMILES")

    # Select SMILES and assay columns
    columns_to_keep = ['SMILES'] + [col for col in assay_columns if col in sdf_df.columns]
    sdf_df = sdf_df[columns_to_keep]
    logging.info(f"Selected assay columns: {columns_to_keep}")

    # Remove duplicate SMILES in Tox21
    sdf_df = sdf_df.drop_duplicates(subset='SMILES', keep='first')
    logging.info(f"After removing duplicate SMILES: {len(sdf_df)} compounds")

    # Load Zhu dataset
    logging.info(f"Loading Zhu dataset: {zhu_csv}")
    try:
        zhu_df = pd.read_csv(zhu_csv)
    except Exception as e:
        logging.error(f"Failed to load Zhu CSV: {e}")
        return

    logging.info(f"Loaded {len(zhu_df)} compounds from Zhu dataset")

    # Remove duplicate SMILES in Zhu
    zhu_df = zhu_df.drop_duplicates(subset='SMILES', keep='first')
    logging.info(f"After removing duplicate SMILES in Zhu: {len(zhu_df)} compounds")

    # Merge on SMILES
    logging.info("Merging Tox21 and Zhu datasets on SMILES")
    combined_df = pd.merge(
        zhu_df,
        sdf_df,
        on='SMILES',
        how='left'  # Keep all Zhu compounds, add assay data where available
    )
    logging.info(f"Merged dataset has {len(combined_df)} compounds")

    # Log merge statistics
    matched = combined_df[columns_to_keep[1:]].notna().any(axis=1).sum()
    logging.info(f"Compounds with assay data: {matched}")
    logging.info(f"Compounds without assay data: {len(combined_df) - matched}")

    # Ensure required columns
    required_columns = ['Name', 'SMILES', 'Toxic', 'LD50', 'Route'] + columns_to_keep[1:]
    missing_columns = [col for col in required_columns if col not in combined_df.columns]
    if missing_columns:
        logging.warning(f"Missing columns in merged dataset: {missing_columns}")
        for col in missing_columns:
            if col not in ['Name', 'SMILES', 'Toxic', 'LD50', 'Route']:
                combined_df[col] = pd.NA

    # Select and order columns
    combined_df = combined_df[required_columns]

    # Validate SMILES again
    combined_df['Mol'] = combined_df['SMILES'].apply(
        lambda x: Chem.MolFromSmiles(x, sanitize=True) if isinstance(x, str) else None
    )
    invalid_smiles = combined_df[combined_df['Mol'].isnull()]['SMILES'].tolist()
    if invalid_smiles:
        logging.warning(f"Invalid SMILES after merge: {invalid_smiles}")
    combined_df = combined_df[combined_df['Mol'].notnull()]
    combined_df = combined_df.drop('Mol', axis=1)
    logging.info(f"Filtered to {len(combined_df)} compounds with valid SMILES")

    # Handle missing Name
    # if 'Name' not in combined_df.columns:
    #     logging.warning("Name column missing, creating from index")
    #     combined_df['Name'] = 'Compound_' + combined_df.index.map(str)
    # else:
    #     combined_df['Name'] = combined_df['Name'].fillna(combined_df.index.map(lambda x: f'Compound_{x}'))
    # logging.info(f"Name column filled: {combined_df['Name'].isna().sum()} missing values")

    # Save CSV
    if max_rows:
        combined_df = combined_df.head(max_rows)
    if combined_df.empty:
        logging.error("No valid compounds after filtering. Cannot save CSV.")
        return
    combined_df.to_csv(output_csv, index=False)
    logging.info(f"Saved {len(combined_df)} compounds to {output_csv}")

if __name__ == "__main__":
    sdf_file = 'data/tox21_10k_data_all.sdf'
    zhu_csv = 'data/tox21.csv'
    output_csv = 'data/tox21_combined.csv'
    assay_columns = [
        'NR-AhR', 'NR-AR', 'NR-AR-LBD', 'NR-Aromatase', 'NR-ER', 'NR-ER-LBD',
        'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53'
    ]
    process_tox21(sdf_file, zhu_csv, output_csv, assay_columns=assay_columns, max_rows=200)