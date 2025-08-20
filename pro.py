import pandas as pd

df = pd.read_csv("data/tox21_combined.csv")
if 'SMILES' in df['SMILES'].values:
    print("Found invalid SMILES entry. Cleaning...")
    df = df[df['SMILES'] != 'SMILES']
    df.to_csv("data/tox21_combined_cleaned.csv", index=False)