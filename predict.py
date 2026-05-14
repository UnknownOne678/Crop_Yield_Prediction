import pandas as pd
import joblib

def predict_yield(new_data):
    """
    Predicts crop yield using the saved models.
    new_data: pandas DataFrame containing the input features.
    """
    print("--- Running Predictions ---")
    
    # Load saved encoders, scaler, and models
    le_Area = joblib.load('models/area_encoder.pkl')
    le_Item = joblib.load('models/item_encoder.pkl')
    scaler = joblib.load('models/scaler.pkl')
    svr_model = joblib.load('models/model.pkl')
    dt_model = joblib.load('models/dt_model.pkl')
    rf_model = joblib.load('models/rf_model.pkl')

    # Encode categorical variables
    new_data['Area_encoded'] = le_Area.transform(new_data['Area'])
    new_data['Item_encoded'] = le_Item.transform(new_data['Item'])
    
    # Define feature columns
    feature_columns = ['Area_encoded', 'Item_encoded', 'Year', 
                       'average_rain_fall_mm_per_year', 'pesticides_tonnes', 'avg_temp']
    X_new = new_data[feature_columns]
    
    # Predict
    predictions_svr = svr_model.predict(X_new)
    predictions_dt = dt_model.predict(X_new)
    predictions_rf = rf_model.predict(X_new)
    
    print("Predictions for input:")
    print(new_data[['Area', 'Item', 'Year']])
    print("-" * 30)
    print(f"Support Vector Machine : {predictions_svr[0]:.2f} hg/ha")
    print(f"Decision Tree          : {predictions_dt[0]:.2f} hg/ha")
    print(f"Random Forest          : {predictions_rf[0]:.2f} hg/ha")
    
    return {
        'SVR': predictions_svr[0],
        'Decision Tree': predictions_dt[0],
        'Random Forest': predictions_rf[0]
    }

if __name__ == "__main__":
    # Sample prediction data
    new_farm = pd.DataFrame({
        'Area': ['Albania'],
        'Item': ['Soybeans'],
        'Year': [1990],
        'average_rain_fall_mm_per_year': [1485],
        'pesticides_tonnes': [121.00],
        'avg_temp': [16.37]
    })
    
    predict_yield(new_farm)
