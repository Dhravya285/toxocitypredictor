import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem import rdFingerprintGenerator
import pubchempy as pcp
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def extract_features(mol, include_common_name=False, assay_data=None):
    """Extract molecular descriptors and optionally CommonName from RDKit Mol object."""
    features = {
        "MolWt": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "NumHDonors": Descriptors.NumHDonors(mol),
        "NumHAcceptors": Descriptors.NumHAcceptors(mol),
        "TPSA": Descriptors.TPSA(mol),
        "NumRotatableBonds": Descriptors.NumRotatableBonds(mol),
        "NumHeteroatoms": rdMolDescriptors.CalcNumHeteroatoms(mol),
        "FractionCSP3": rdMolDescriptors.CalcFractionCSP3(mol),
        "NumRings": rdMolDescriptors.CalcNumRings(mol),
        "NumAromaticRings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "Chi0v": rdMolDescriptors.CalcChi0v(mol),
    }

    # Add Morgan fingerprint features using MorganGenerator
    fp_generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)
    fp = fp_generator.GetFingerprint(mol)
    fp_bits = list(fp)
    for i, bit in enumerate(fp_bits):
        features[f"MorganFP_{i}"] = bit

    # Add real Tox21 assay features if provided
    if assay_data is not None:
        assay_columns = [
            'NR-AhR', 'NR-AR', 'NR-AR-LBD', 'NR-Aromatase', 'NR-ER', 'NR-ER-LBD',
            'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53'
        ]
        for assay in assay_columns:
            features[assay + '_Activity'] = assay_data.get(assay, 0)

    if include_common_name:
        smiles = Chem.MolToSmiles(mol)
        try:
            compounds = pcp.get_compounds(smiles, 'smiles', timeout=5)
            if compounds:
                features["CommonName"] = compounds[0].iupac_name or compounds[0].synonyms[0] if compounds[0].synonyms else "Unknown"
            else:
                features["CommonName"] = "Unknown"
        except Exception:
            features["CommonName"] = "Compound_" + smiles[:10].replace("=", "").replace("(", "").replace(")")

    return features

def extract_features_df(df, include_assay_features=True):
    """Extract features for a DataFrame, ensuring assay columns have '_Activity' suffix."""
    features = []
    assay_cols = [col for col in df.columns if col.startswith(('NR-', 'SR-'))] if include_assay_features else []
    for _, row in df.iterrows():
        mol = Chem.MolFromSmiles(row['SMILES'])
        if mol is None:
            logging.warning(f"Skipping invalid SMILES: {row['SMILES']}")
            continue
        feat = extract_features(mol, assay_data=row.to_dict() if include_assay_features else None)
        for col in assay_cols:
            feat[col + '_Activity'] = row[col] if pd.notna(row[col]) else 0
        features.append(feat)
    return pd.DataFrame(features)