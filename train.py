import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

def evaluate_with_percentage(y_true, y_pred, label=""):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    y_mean = np.mean(y_true)

    print(f"\n{label}")
    print(f"MAE  : ({(mae/y_mean)*100:.2f}%)")
    print(f"MSE  : ({(mse/(y_mean*y_mean))*100:.2f}%)")
    print(f"RMSE : ({(rmse/y_mean)*100:.2f}%)")
    print(f"R²   : ({r2*100:.2f}%)")

def train_models(data_path='Dataset_yield_df_cleaned.csv'):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please run data_preprocessing.py first.")
        
    ds = pd.read_csv(data_path)
    
    # Define input and output features
    input_features = ['Area_encoded', 'Item_encoded', 'Year',
                      'average_rain_fall_mm_per_year', 'pesticides_tonnes', 'avg_temp']

    X = ds[input_features]
    y = ds['hg/ha_yield']

    # Split dataset
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Ensure models directory exists
    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler.pkl')

    print("--- Training Models ---")

    # 1. Support Vector Regression
    print("Training SVR...")
    svr_model = SVR(kernel='rbf', C=1.0)
    svr_model.fit(X_train, y_train)
    joblib.dump(svr_model, 'models/model.pkl')
    y_val_pred_svr = svr_model.predict(X_val)
    y_test_pred_svr = svr_model.predict(X_test)
    evaluate_with_percentage(y_val, y_val_pred_svr, "SVR - Validation")
    evaluate_with_percentage(y_test, y_test_pred_svr, "SVR - Testing")

    # 2. Decision Tree Regression
    print("\nTraining Decision Tree...")
    dt_model = DecisionTreeRegressor(random_state=5)
    dt_model.fit(X_train, y_train)
    joblib.dump(dt_model, 'models/dt_model.pkl')
    y_val_pred_dt = dt_model.predict(X_val)
    y_test_pred_dt = dt_model.predict(X_test)
    evaluate_with_percentage(y_val, y_val_pred_dt, "Decision Tree - Validation")
    evaluate_with_percentage(y_test, y_test_pred_dt, "Decision Tree - Testing")

    # 3. Random Forest Regression
    print("\nTraining Random Forest...")
    rf_model = RandomForestRegressor(n_estimators=11, random_state=42)
    rf_model.fit(X_train, y_train)
    joblib.dump(rf_model, 'models/rf_model.pkl')
    y_val_pred_rf = rf_model.predict(X_val)
    y_test_pred_rf = rf_model.predict(X_test)
    evaluate_with_percentage(y_val, y_val_pred_rf, "Random Forest - Validation")
    evaluate_with_percentage(y_test, y_test_pred_rf, "Random Forest - Testing")

    print("\nModel training and evaluation complete.")

if __name__ == "__main__":
    train_models()
