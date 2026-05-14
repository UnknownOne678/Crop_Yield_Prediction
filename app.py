import streamlit as st
import pandas as pd
import joblib
import os
from predict import predict_yield

# Setup page configuration
st.set_page_config(
    page_title="Crop Yield Prediction",
    page_icon="🌾",
    layout="wide"
)

# Main Title
st.title("🌾 Crop Yield Prediction Dashboard")
st.markdown("Enter the farm details in the sidebar to predict the crop yield using our trained Machine Learning models.")

# Check if models exist
if not os.path.exists('models/area_encoder.pkl'):
    st.error("Error: Models not found in the 'models/' directory. Please ensure you have run the training pipeline (`python main.py`) first.")
    st.stop()

# Load encoders to populate dropdowns
@st.cache_resource
def load_categories():
    le_Area = joblib.load('models/area_encoder.pkl')
    le_Item = joblib.load('models/item_encoder.pkl')
    return le_Area.classes_.tolist(), le_Item.classes_.tolist()

areas, items = load_categories()

# Sidebar for inputs
with st.sidebar:
    st.header("Farm Input Parameters")
    
    selected_area = st.selectbox("Select Area / Country", areas, index=areas.index('Albania') if 'Albania' in areas else 0)
    selected_item = st.selectbox("Select Crop Item", items, index=items.index('Soybeans') if 'Soybeans' in items else 0)
    
    year = st.number_input("Year", min_value=1900, max_value=2100, value=1990, step=1)
    rainfall = st.number_input("Average Rainfall (mm/year)", min_value=0.0, max_value=10000.0, value=1485.0, step=10.0)
    pesticides = st.number_input("Pesticides Used (Tonnes)", min_value=0.0, max_value=1000000.0, value=121.0, step=1.0)
    avg_temp = st.number_input("Average Temperature (°C)", min_value=-30.0, max_value=60.0, value=16.37, step=0.1)
    
    st.markdown("---")
    predict_button = st.button("Predict Yield 🚀", use_container_width=True, type="primary")

# Execution Logic
if predict_button:
    new_farm = pd.DataFrame({
        'Area': [selected_area],
        'Item': [selected_item],
        'Year': [year],
        'average_rain_fall_mm_per_year': [rainfall],
        'pesticides_tonnes': [pesticides],
        'avg_temp': [avg_temp]
    })
    
    with st.spinner("Running Machine Learning Models..."):
        predictions = predict_yield(new_farm)
        
        if predictions:
            st.success(f"Predictions generated for **{selected_item}** in **{selected_area}**!")
            
            # Display the predictions in Metric Cards
            st.markdown("### Prediction Results")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(label="🌲 Random Forest", value=f"{predictions['Random Forest']:,.2f} hg/ha")
            with col2:
                st.metric(label="🌳 Decision Tree", value=f"{predictions['Decision Tree']:,.2f} hg/ha")
            with col3:
                st.metric(label="📈 Support Vector Machine", value=f"{predictions['SVR']:,.2f} hg/ha")
        else:
            st.error("Failed to generate predictions. Check the backend logs.")
else:
    st.info("👈 Adjust the parameters in the sidebar and click 'Predict Yield' to see results.")
    
    with st.expander("Show Supported Crops"):
        st.write(", ".join(items))
