import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import sys

# Add current directory to path (we're already in backend)
sys.path.append('.')

def load_models_and_preprocessor():
    """Load trained models and preprocessor"""
    models = {}
    try:
        # Load models from the src/models/ directory
        models["Decision Tree"] = joblib.load('models/decision_tree_model.pkl')
        models["Random Forest"] = joblib.load('models/random_forest_model.pkl')
        models["XGBoost"] = joblib.load('models/xgboost_model.pkl')
        preprocessor = joblib.load('models/preprocessor.pkl')
        performance = joblib.load('models/model_performance.pkl')
        return models, preprocessor, performance
    except FileNotFoundError as e:
        st.error(f"Model files not found. Please run the training script first. Error: {e}")
        st.error("Make sure you're running this from the src directory and models have been trained.")
        return None, None, None

def main():
    st.set_page_config(
        page_title="Housing Price Predictor",
        page_icon="🏠",
        layout="wide"
    )
    
    st.title("🏠 California Housing Price Predictor")
    st.markdown("---")
    
    # Load models
    models, preprocessor, performance = load_models_and_preprocessor()
    
    if models is None:
        st.error("Please run the training script first to generate the models.")
        st.code("python train_models.py")
        st.info("Make sure you're running this from the src directory where the models folder exists.")
        return
    
    # Sidebar for model selection and information
    st.sidebar.header("Model Selection")
    selected_model = st.sidebar.selectbox(
        "Choose a model:",
        ["Decision Tree", "Random Forest", "XGBoost"]
    )
    
    # Display model performance in sidebar
    st.sidebar.header("Model Performance")
    if performance and selected_model in performance:
        perf = performance[selected_model]
        st.sidebar.metric("Test MAE", f"${perf['test_mae']:,.0f}")
    
    # Main content area
    st.header("Enter Housing Features")
    
    # Create input fields for most important features
    col1_1, col1_2 = st.columns(2)
    
    # Quick location selector
    st.write("**Quick Location Select:**")
    location_options = {
        "Custom": "Use manual coordinates below",
        "Los Angeles": (-118.2437, 34.0522),
        "San Francisco": (-122.4194, 37.7749),
        "San Diego": (-117.1611, 32.7157),
        "Sacramento": (-121.4686, 38.5816),
        "Fresno": (-119.7871, 36.7378),
        "Oakland": (-122.2712, 37.8044)
    }
    
    selected_location = st.selectbox(
        "Choose a California city:",
        options=list(location_options.keys()),
        index=0,
        help="Select a preset location or use Custom for manual coordinates"
    )
    
    # Set default coordinates based on selection
    if selected_location != "Custom":
        default_lon, default_lat = location_options[selected_location]
    else:
        default_lon, default_lat = -122.23, 37.88

    with col1_1:
        longitude = st.number_input(
            "Longitude", 
            min_value=-180.0, 
            max_value=180.0, 
            value=default_lon,
            help="How far west the house is (higher = farther west)"
        )
        
        latitude = st.number_input(
            "Latitude", 
            min_value=-90.0, 
            max_value=90.0, 
            value=default_lat,
            help="How far north the house is (higher = farther north)"
        )
        
        housing_median_age = st.number_input(
            "Housing Median Age (years)", 
            min_value=1, 
            max_value=100, 
            value=25,
            help="Median age of houses in the block"
        )
    
    with col1_2:
        median_income = st.number_input(
            "Median Income (tens of thousands USD)", 
            min_value=0.5, 
            max_value=15.0, 
            value=5.0,
            step=0.1,
            help="Median income in tens of thousands of US dollars"
        )
        
        ocean_proximity = st.selectbox(
            "Ocean Proximity",
            options=["NEAR BAY", "INLAND", "<1H OCEAN", "NEAR OCEAN", "ISLAND"],
            index=0,
            help="Location relative to ocean/sea"
        )
        
    st.subheader("Household Characteristics")
    st.write("Enter these values to calculate important derived features:")
    
    col2_1, col2_2 = st.columns(2)
    
    with col2_1:
        rooms_per_household = st.number_input(
            "Rooms per Household", 
            min_value=1.0, 
            max_value=20.0, 
            value=6.0,
            step=0.1,
            help="Average number of rooms per household in the area"
        )
        
        bedrooms_per_room = st.number_input(
            "Bedrooms per Room Ratio", 
            min_value=0.1, 
            max_value=1.0, 
            value=0.2,
            step=0.01,
            help="Ratio of bedrooms to total rooms (typically 0.15-0.25)"
        )
    
    with col2_2:
        population_per_household = st.number_input(
            "Population per Household", 
            min_value=1.0, 
            max_value=10.0, 
            value=3.0,
            step=0.1,
            help="Average number of people per household"
        )
    
    # Location Map
    st.subheader("📍 Location Preview")
    
    # Create columns for map and summary
    map_col, summary_col = st.columns([2, 1])
    
    with map_col:
        # Create map data
        map_data = pd.DataFrame({
            'lat': [latitude],
            'lon': [longitude]
        })
        
        # Display map with the selected location
        if -125 <= longitude <= -114 and 32 <= latitude <= 42:  # California bounds
            st.map(map_data, zoom=10)
            st.info(f"📍 **Selected Location**: {latitude:.4f}°N, {longitude:.4f}°W")
            
            # Show location context
            if ocean_proximity == "NEAR BAY":
                location_context = "🌊 Near San Francisco Bay area"
            elif ocean_proximity == "<1H OCEAN":
                location_context = "🏖️ Less than 1 hour from ocean"
            elif ocean_proximity == "NEAR OCEAN":
                location_context = "🌊 Near ocean coastline"
            elif ocean_proximity == "INLAND":
                location_context = "🏔️ Inland California location"
            else:  # ISLAND
                location_context = "🏝️ Island location"
                
            st.write(f"**Location Type**: {location_context}")
        else:
            st.warning("⚠️ Coordinates are outside California. Please enter valid California coordinates.")
            st.info("**California bounds**: Latitude: 32-42°N, Longitude: -125 to -114°W")
    
    with summary_col:
        st.subheader("📋 Input Summary")
        st.write(f"**📍 Location**: {selected_location}")
        st.write(f"**🏠 Housing Age**: {housing_median_age} years")
        st.write(f"**💰 Median Income**: ${median_income * 10000:,.0f}")
        st.write(f"**🌊 Ocean Proximity**: {ocean_proximity}")
        st.write("**🏘️ Household Characteristics**:")
        st.write(f"   • Rooms/household: {rooms_per_household:.1f}")
        st.write(f"   • Bedrooms ratio: {bedrooms_per_room:.2f}")
        st.write(f"   • People/household: {population_per_household:.1f}")
    
    # Prediction button
    if st.button("🔮 Predict House Price", type="primary", use_container_width=True):
        # Prepare input data with reduced feature set (matching training)
        input_data = {
            'longitude': longitude,
            'latitude': latitude,
            'housing_median_age': housing_median_age,
            'median_income': median_income,
            'ocean_proximity': ocean_proximity,
            'rooms_per_household': rooms_per_household,
            'bedrooms_per_room': bedrooms_per_room,
            'population_per_household': population_per_household
        }
        
        try:
            # Preprocess the input using reduced feature set
            processed_input = preprocessor.preprocess_single_prediction(input_data)
            
            # Make prediction
            prediction = models[selected_model].predict(processed_input)[0]
            
            # Display prediction
            st.success(f"Predicted House Price: **${prediction:,.0f}**")
            
            st.info(f"""
            **Used Features:**
            - Location: ({longitude:.3f}, {latitude:.3f})
            - Median Income: ${median_income * 10000:,.0f}
            - Housing Age: {housing_median_age} years
            - Ocean Proximity: {ocean_proximity}
            - Rooms per household: {rooms_per_household:.2f}
            - Bedrooms per room ratio: {bedrooms_per_room:.3f}
            - Population per household: {population_per_household:.2f}
            """)
            
        except Exception as e:
            st.error(f"Error making prediction: {e}")
            st.error("Please retrain the models using: `python train_models.py`")
    
    # Display all model performances
    st.markdown("---")
    st.header("📊 Model Performance Comparison")
    
    if performance:
        perf_df = pd.DataFrame(performance).T
        perf_df = perf_df.round(4)
        
        # Create metrics column for MAE only
        st.subheader("MAE (Mean Absolute Error) - Test")
        for model_name in perf_df.index:
            mae = perf_df.loc[model_name, 'test_mae']
            st.metric(model_name, f"${mae:,.0f}")
        
        # Show only MAE in performance table
        st.subheader("Model Performance - MAE Only")
        mae_df = perf_df[['test_mae']].rename(columns={'test_mae': 'Test MAE ($)'})
        st.dataframe(mae_df, use_container_width=True)

if __name__ == "__main__":
    main()