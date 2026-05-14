import os
import shutil
from data_preprocessing import load_and_preprocess_data
from train import train_models
from predict import predict_yield
import pandas as pd

def main():
    print("=== Crop Yield Prediction Pipeline ===")
    
    dataset_path = 'yield_df.csv'
    
    if not os.path.exists(dataset_path):
        print(f"Error: {dataset_path} not found in the project directory.")
        print("Please ensure the dataset is present before running.")
        return

    # 1. Preprocess Data
    print("\n--- Step 1: Data Preprocessing ---")
    load_and_preprocess_data(dataset_path)
    
    # 2. Train Models
    print("\n--- Step 2: Model Training ---")
    train_models('Dataset_yield_df_cleaned.csv')
    
    # 3. Predict
    print("\n--- Step 3: Prediction Example ---")
    new_farm = pd.DataFrame({
        'Area': ['Albania'],
        'Item': ['Soybeans'],
        'Year': [1990],
        'average_rain_fall_mm_per_year': [1485],
        'pesticides_tonnes': [121.00],
        'avg_temp': [16.37]
    })
    predict_yield(new_farm)
    
    print("\nPipeline execution finished successfully.")

if __name__ == "__main__":
    main()
