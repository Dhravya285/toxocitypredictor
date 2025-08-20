import os
from src.model import train_model

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    train_file_path = os.path.join(script_dir, "data", "tox21_combined_cleaned.csv")
    train_model(train_file_path)