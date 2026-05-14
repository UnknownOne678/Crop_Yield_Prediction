import pandas as pd
from sklearn.preprocessing import LabelEncoder
import joblib
import os

def load_and_preprocess_data(file_path='Dataset_yield_df.csv'):
    """
    Loads the dataset, handles missing or unnecessary columns, and applies LabelEncoding.
    Returns the preprocessed DataFrame.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}")
        
    ds = pd.read_csv(file_path)
    
    # Check for null values
    null_counts = ds.isnull().sum()
    print("Null values check:\n", null_counts)
    
    if 'Unnamed: 0' in ds.columns:
        ds.drop('Unnamed: 0', axis=1, inplace=True)
        print("Dropped 'Unnamed: 0' column.")

    # Apply Label Encoding
    le_Area = LabelEncoder()
    le_Item = LabelEncoder()
    
    ds['Area_encoded'] = le_Area.fit_transform(ds['Area'])
    ds['Item_encoded'] = le_Item.fit_transform(ds['Item'])
    
    # Save encoders for later use during prediction
    # Ensure models directory exists
    os.makedirs('models', exist_ok=True)
    joblib.dump(le_Area, 'models/area_encoder.pkl')
    joblib.dump(le_Item, 'models/item_encoder.pkl')
    print("Label encoders saved to 'models/' directory.")
    
    # Save the cleaned and encoded dataset
    ds.to_csv('Dataset_yield_df_cleaned.csv', index=False)
    print("Cleaned dataset saved as 'Dataset_yield_df_cleaned.csv'.")
    
    return ds

if __name__ == "__main__":
    df = load_and_preprocess_data()
    print("Data preprocessing complete. Shape:", df.shape)
