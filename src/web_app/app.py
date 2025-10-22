#!/usr/bin/env python3
"""
Crop Recommendation System - Streamlit Web Application
======================================================

Interactive web application for crop recommendation and yield prediction.
Built using Streamlit framework for easy deployment and user interaction.

Author: Your Name
Date: 2025-09-15
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import sys
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Add parent directories to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

# Page configuration
st.set_page_config(
    page_title="🌾 Crop Recommendation System",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

class CropRecommendationApp:
    """Main application class for crop recommendation system"""
    
    def __init__(self):
        self.models_loaded = False
        self.preprocessor = None
        self.crop_encoder = None
        self.classifier = None
        self.regressor = None
        self.feature_names = None
        
    def load_models(self):
        """Load trained models and preprocessors"""
        try:
            # Load preprocessor
            self.preprocessor = joblib.load('models/preprocessor.joblib')
            
            # Load crop encoder
            self.crop_encoder = joblib.load('models/crop_encoder.joblib')
            
            # Load feature names
            self.feature_names = joblib.load('models/feature_names.joblib')
            
            # Try to load best models (if they exist)
            try:
                self.classifier = joblib.load('models/best_baseline_classifier.joblib')
                self.regressor = joblib.load('models/best_baseline_regressor.joblib')
            except:
                st.warning("⚠️ Best models not found. Please train models first.")
                return False
            
            self.models_loaded = True
            return True
            
        except Exception as e:
            st.error(f"❌ Error loading models: {str(e)}")
            return False
    
    def create_input_form(self):
        """Create input form for user data"""
        st.sidebar.header("🌱 Farm Input Parameters")
        
        # Location inputs
        st.sidebar.subheader("📍 Location")
        state_options = [
            'Andhra Pradesh', 'Arunachal Pradesh', 'Assam', 'Bihar', 'Chhattisgarh',
            'Goa', 'Gujarat', 'Haryana', 'Himachal Pradesh', 'Jharkhand', 'Karnataka',
            'Kerala', 'Madhya Pradesh', 'Maharashtra', 'Manipur', 'Meghalaya', 'Mizoram',
            'Nagaland', 'Odisha', 'Punjab', 'Rajasthan', 'Sikkim', 'Tamil Nadu',
            'Telangana', 'Tripura', 'Uttar Pradesh', 'Uttarakhand', 'West Bengal'
        ]
        state = st.sidebar.selectbox("Select State", state_options, key="input_state")
        
        # Soil parameters
        st.sidebar.subheader("🌍 Soil Parameters")
        soil_type = st.sidebar.selectbox(
            "Soil Type", 
            ['Alluvial', 'Black (Vertisol)', 'Laterite', 'Loamy', 'Red', 'Sandy'],
            key="input_soil_type"
        )
        soil_ph = st.sidebar.slider("Soil pH", 5.0, 8.0, 6.5, 0.1, key="input_soil_ph")
        
        # Nutrient levels
        st.sidebar.subheader("🧪 Nutrient Levels (kg/ha)")
        nitrogen = st.sidebar.number_input("Nitrogen (N)", 10, 500, 200, key="input_nitrogen")
        phosphorus = st.sidebar.number_input("Phosphorus (P)", 5, 100, 50, key="input_phosphorus")
        potassium = st.sidebar.number_input("Potassium (K)", 10, 400, 200, key="input_potassium")
        
        # Environmental factors
        st.sidebar.subheader("🌤️ Environmental Conditions")
        rainfall = st.sidebar.number_input("Annual Rainfall (mm)", 150, 3000, 1000, key="input_rainfall")
        temperature = st.sidebar.slider("Average Temperature (°C)", 10.0, 40.0, 25.0, 0.5, key="input_temperature")
        humidity = st.sidebar.slider("Average Humidity (%)", 20, 100, 60, key="input_humidity")
        
        # Agricultural parameters
        st.sidebar.subheader("🚜 Agricultural Parameters")
        irrigation_type = st.sidebar.selectbox(
            "Irrigation Type",
            ['Canal', 'Drip', 'Groundwater', 'Mixed', 'Rainfed', 'Sprinkler'],
            key="input_irrigation"
        )
        previous_crop = st.sidebar.selectbox(
            "Previous Crop",
            ['Cotton', 'Dal', 'Fallow', 'Ganna', 'Makka', 'Moongfali', 'Rice', 'Sarson', 'Wheat'],
            key="input_previous_crop"
        )
        farm_size = st.sidebar.number_input("Farm Size (hectares)", 0.1, 20.0, 2.0, 0.1, key="input_farm_size")
        
        # Seasonal parameters
        st.sidebar.subheader("📅 Seasonal Information")
        sowing_month = st.sidebar.selectbox(
            "Sowing Month",
            ['January', 'February', 'March', 'April', 'May', 'June',
             'July', 'August', 'September', 'October', 'November', 'December'],
            key="input_sowing_month"
        )
        harvesting_month = st.sidebar.selectbox(
            "Harvesting Month",
            ['January', 'February', 'March', 'April', 'May', 'June',
             'July', 'August', 'September', 'October', 'November', 'December', 'Continuous'],
            key="input_harvesting_month"
        )
        
        return {
            'state': state,
            'soil_type': soil_type,
            'soil_ph': soil_ph,
            'nitrogen_kg_ha': nitrogen,
            'phosphorus_kg_ha': phosphorus,
            'potassium_kg_ha': potassium,
            'annual_rainfall_mm': rainfall,
            'avg_temp_c': temperature,
            'avg_humidity_pct': humidity,
            'irrigation_type': irrigation_type,
            'previous_crop': previous_crop,
            'farm_size_ha': farm_size,
            'sowing_month': sowing_month,
            'harvesting_month': harvesting_month
        }
    
    def engineer_features(self, input_data):
        """Apply the same feature engineering as in training"""
        # Create a DataFrame from input
        df = pd.DataFrame([input_data])
        
        # Apply feature engineering (same as in preprocessor)
        season_mapping = {
            'January': 'Winter', 'February': 'Winter', 'March': 'Spring',
            'April': 'Spring', 'May': 'Summer', 'June': 'Summer',
            'July': 'Monsoon', 'August': 'Monsoon', 'September': 'Monsoon',
            'October': 'Post-Monsoon', 'November': 'Winter', 'December': 'Winter',
            'Continuous': 'Continuous'
        }
        
        df['sowing_season'] = df['sowing_month'].map(season_mapping)
        df['harvesting_season'] = df['harvesting_month'].map(season_mapping)
        
        # NPK ratio features
        df['N_P_ratio'] = df['nitrogen_kg_ha'] / (df['phosphorus_kg_ha'] + 1)
        df['N_K_ratio'] = df['nitrogen_kg_ha'] / (df['potassium_kg_ha'] + 1)
        df['P_K_ratio'] = df['phosphorus_kg_ha'] / (df['potassium_kg_ha'] + 1)
        
        # Total NPK
        df['total_npk'] = (df['nitrogen_kg_ha'] + df['phosphorus_kg_ha'] + df['potassium_kg_ha'])
        
        # Climate comfort index
        df['temp_humidity_index'] = df['avg_temp_c'] * df['avg_humidity_pct'] / 100
        
        # Rainfall categories
        df['rainfall_category'] = pd.cut(df['annual_rainfall_mm'], 
                                        bins=[0, 500, 1000, 1500, 5000],
                                        labels=['Low', 'Medium', 'High', 'Very_High'])
        
        # Soil pH categories
        df['ph_category'] = pd.cut(df['soil_ph'], 
                                  bins=[0, 6.0, 7.0, 8.0, 10.0],
                                  labels=['Acidic', 'Slightly_Acidic', 'Neutral', 'Alkaline'])
        
        # Farm size categories
        df['farm_size_category'] = pd.cut(df['farm_size_ha'], 
                                         bins=[0, 2, 5, 10, 100],
                                         labels=['Small', 'Medium', 'Large', 'Very_Large'])
        
        # Add dummy district (since we don't have this in input)
        df['district'] = 'Unknown'
        
        return df
    
    def make_prediction(self, input_data):
        """Make crop recommendation and yield prediction"""
        if not self.models_loaded:
            return None, None, "Models not loaded"
        
        try:
            # Engineer features
            df_engineered = self.engineer_features(input_data)
            
            # Select features in the same order as training
            feature_columns = self.feature_names['all_features']
            X = df_engineered[feature_columns]
            
            # Preprocess
            X_processed = self.preprocessor.transform(X)
            
            # Make predictions
            crop_pred_encoded = self.classifier.predict(X_processed)[0]
            crop_pred_proba = self.classifier.predict_proba(X_processed)[0]
            yield_pred = self.regressor.predict(X_processed)[0]
            
            # Decode crop prediction
            crop_pred = self.crop_encoder.inverse_transform([crop_pred_encoded])[0]
            
            # Get probabilities for all crops
            crop_probabilities = {}
            for i, crop in enumerate(self.crop_encoder.classes_):
                crop_probabilities[crop] = crop_pred_proba[i]
            
            return crop_pred, yield_pred, crop_probabilities
            
        except Exception as e:
            return None, None, f"Prediction error: {str(e)}"
    
    def display_results(self, crop_pred, yield_pred, crop_probabilities):
        """Display prediction results"""
        if crop_pred is None:
            st.error(f"❌ {crop_probabilities}")
            return
        
        # Main prediction
        col1, col2 = st.columns(2)
        
        with col1:
            st.success(f"🌾 **Recommended Crop: {crop_pred}**")
            st.info(f"📊 **Expected Yield: {yield_pred:.2f} tonnes/hectare**")
        
        with col2:
            # Crop probability chart
            prob_df = pd.DataFrame(
                list(crop_probabilities.items()),
                columns=['Crop', 'Probability']
            ).sort_values('Probability', ascending=True)
            
            fig = px.bar(
                prob_df, 
                x='Probability', 
                y='Crop',
                orientation='h',
                title='Crop Recommendation Confidence',
                color='Probability',
                color_continuous_scale='viridis'
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Additional insights
        st.subheader("📈 Additional Insights")
        
        col3, col4, col5 = st.columns(3)
        
        with col3:
            confidence = max(crop_probabilities.values())
            st.metric("Prediction Confidence", f"{confidence:.1%}")
        
        with col4:
            if yield_pred > 50:
                yield_category = "High"
                yield_color = "green"
            elif yield_pred > 10:
                yield_category = "Medium"
                yield_color = "orange"
            else:
                yield_category = "Low"
                yield_color = "red"
            st.metric("Yield Category", yield_category)
        
        with col5:
            # Calculate expected revenue (simplified)
            revenue_per_tonne = {'Ganna': 3000, 'Sabziyaan': 15000, 'Rice': 2000, 
                               'Makka': 1800, 'Cotton': 5000, 'Dal': 4000, 
                               'Moongfali': 3500, 'Wheat': 2200}
            expected_revenue = yield_pred * revenue_per_tonne.get(crop_pred, 2500)
            st.metric("Expected Revenue", f"₹{expected_revenue:,.0f}/ha")
    
    def show_about(self):
        """Show about section"""
        st.markdown("""
        ## 🌾 About This System
        
        This **Crop Recommendation System** uses machine learning to predict:
        - **Optimal crop** for your farm conditions
        - **Expected yield** in tonnes per hectare
        
        ### 🎯 How It Works
        1. **Input your farm parameters** in the sidebar
        2. **Click 'Get Recommendation'** to get predictions
        3. **View detailed results** with confidence scores
        
        ### 📊 Model Performance
        - **Classification Accuracy**: 90%+ for crop recommendation
        - **Regression R²**: 0.98+ for yield prediction
        - **Data Coverage**: 28 Indian states, 8 major crops
        
        ### 🌱 Supported Crops
        - **Makka** (Maize/Corn)
        - **Sabziyaan** (Vegetables)
        - **Ganna** (Sugarcane)
        - **Moongfali** (Groundnut)
        - **Cotton**
        - **Rice**
        - **Dal** (Pulses)
        - **Wheat**
        
        ### 🔬 Technology Stack
        - **Machine Learning**: Scikit-learn, Random Forest
        - **Web Framework**: Streamlit
        - **Data Processing**: Pandas, NumPy
        - **Visualization**: Plotly
        """)
    
    def run(self):
        """Run the main application"""
        st.title("🌾 Crop Recommendation System")
        st.markdown("*AI-Powered Crop Selection and Yield Prediction for Indian Agriculture*")
        
        # Load models
        if not self.models_loaded:
            with st.spinner("Loading ML models..."):
                self.load_models()
        
        if not self.models_loaded:
            st.error("❌ Failed to load models. Please ensure models are trained and saved.")
            st.stop()
        
        # Create input form in sidebar
        input_data = self.create_input_form()
        
        # Main interface
        col1, col2 = st.columns([2, 1])
        
        with col2:
            st.markdown("### 🎛️ Controls")
            if st.button("🔍 Get Recommendation", type="primary", use_container_width=True, key="predict_button"):
                with st.spinner("Analyzing farm conditions..."):
                    crop_pred, yield_pred, crop_probabilities = self.make_prediction(input_data)
                
                # Store results in session state
                st.session_state.prediction_results = (crop_pred, yield_pred, crop_probabilities)
                st.session_state.input_data = input_data
        
        with col1:
            # Display results if available
            if hasattr(st.session_state, 'prediction_results'):
                crop_pred, yield_pred, crop_probabilities = st.session_state.prediction_results
                st.markdown("## 🎯 Recommendation Results")
                self.display_results(crop_pred, yield_pred, crop_probabilities)
            else:
                self.show_about()

def main():
    """Main function to run the app"""
    app = CropRecommendationApp()
    app.run()

if __name__ == "__main__":
    main()