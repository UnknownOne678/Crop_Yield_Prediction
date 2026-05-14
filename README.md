# Crop Yield Prediction - Minor Project

## Project Overview
This project is developed as part of our 6th-semester minor project. The main goal is to build a reliable Machine Learning system to predict crop yields (hg/ha) based on environmental data. We have implemented a full pipeline that handles data cleaning, feature encoding, and multi-model regression to analyze agricultural output. We used SVR, Decision tree and Random forest regression and compared the results.

## Tech Stack
- **Language:** Python 3.x
- **Libraries:** Pandas, Scikit-learn, NumPy, Matplotlib, Seaborn
- **Deployment:** Streamlit (Web Dashboard)
- **Serialization:** Joblib

## Methodology
The project follows a standard machine learning workflow:
1. **Data Preprocessing:** Handled missing values, dropped redundant columns, and applied Label Encoding for categorical data (Area and Item).
2. **Feature Scaling:** Used `StandardScaler` for normalizing environmental features.
3. **Model Training:** We implemented and compared three regression algorithms:
   - Support Vector Regression (SVR)
   - Decision Tree Regressor
   - Random Forest Regressor
4. **Evaluation:** Models were evaluated using R-squared, MAE, and RMSE scores.

## Installation and Setup
1. **Clone the project:**
   ```bash
   git clone <repo-link>
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Dataset:** Ensure `yield_df.csv` is present in the root directory.

## Execution
### 1. Training the Pipeline
Run the main script to start preprocessing and training:
```bash
python main.py
```
This will save the trained models and encoders into the `models/` directory.

### 2. Launching the Web App
We used Streamlit to create an interactive interface. To run it:
```bash
streamlit run app.py
```

### 3. Visualizations
To see the data analysis plots and correlation heatmaps:
```bash
python visualize.py
```

## Results
During testing, we found that the **Random Forest Regressor** provided the highest accuracy for our dataset. Detailed results can be seen in the console during the training phase.

## Future Scope
- Integration of real-time weather APIs.
- Deployment on cloud platforms (Heroku/AWS).
- Expanding the dataset for more regions and crop types.
