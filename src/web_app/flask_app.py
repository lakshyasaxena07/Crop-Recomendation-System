"""
🌾 Crop Recommendation System - Flask Web Application

A Flask-based web application for crop recommendation and yield prediction
using machine learning models trained on Indian agricultural data.

Author: Crop Recommendation Team
Date: 2025-09-15
"""

import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
import plotly.graph_objs as go
import plotly.utils

# Add parent directories to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'crop_recommendation_secret_key_2025'

class CropRecommendationService:
    """Service class for crop recommendation and yield prediction"""
    
    def __init__(self):
        self.models_loaded = False
        self.preprocessor = None
        self.crop_encoder = None
        self.classifier = None
        self.regressor = None
        self.feature_names = None
        self.load_models()
        
    def load_models(self):
        """Load trained models and preprocessors"""
        try:
            models_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models')
            
            # Load preprocessor
            self.preprocessor = joblib.load(os.path.join(models_path, 'preprocessor.joblib'))
            
            # Load crop encoder
            self.crop_encoder = joblib.load(os.path.join(models_path, 'crop_encoder.joblib'))
            
            # Load feature names
            self.feature_names = joblib.load(os.path.join(models_path, 'feature_names.joblib'))
            
            # Load best models
            self.classifier = joblib.load(os.path.join(models_path, 'best_baseline_classifier.joblib'))
            self.regressor = joblib.load(os.path.join(models_path, 'best_baseline_regressor.joblib'))
            
            self.models_loaded = True
            print("✅ Models loaded successfully")
            return True
            
        except Exception as e:
            print(f"❌ Error loading models: {str(e)}")
            return False
    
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
                crop_probabilities[crop] = float(crop_pred_proba[i])
            
            return crop_pred, float(yield_pred), crop_probabilities
            
        except Exception as e:
            return None, None, f"Prediction error: {str(e)}"

# Initialize the service
crop_service = CropRecommendationService()

@app.route('/')
def index():
    """Main page with input form"""
    # State options
    state_options = [
        'Andhra Pradesh', 'Arunachal Pradesh', 'Assam', 'Bihar', 'Chhattisgarh',
        'Goa', 'Gujarat', 'Haryana', 'Himachal Pradesh', 'Jharkhand', 'Karnataka',
        'Kerala', 'Madhya Pradesh', 'Maharashtra', 'Manipur', 'Meghalaya', 'Mizoram',
        'Nagaland', 'Odisha', 'Punjab', 'Rajasthan', 'Sikkim', 'Tamil Nadu',
        'Telangana', 'Tripura', 'Uttar Pradesh', 'Uttarakhand', 'West Bengal'
    ]
    
    # Other options
    soil_types = ['Alluvial', 'Black (Vertisol)', 'Laterite', 'Loamy', 'Red', 'Sandy']
    irrigation_types = ['Canal', 'Drip', 'Groundwater', 'Mixed', 'Rainfed', 'Sprinkler']
    previous_crops = ['Cotton', 'Dal', 'Fallow', 'Ganna', 'Makka', 'Moongfali', 'Rice', 'Sarson', 'Wheat']
    months = ['January', 'February', 'March', 'April', 'May', 'June',
              'July', 'August', 'September', 'October', 'November', 'December']
    harvesting_months = months + ['Continuous']
    
    return render_template('index.html', 
                         state_options=state_options,
                         soil_types=soil_types,
                         irrigation_types=irrigation_types,
                         previous_crops=previous_crops,
                         months=months,
                         harvesting_months=harvesting_months)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request"""
    try:
        # Extract form data
        input_data = {
            'state': request.form['state'],
            'soil_type': request.form['soil_type'],
            'soil_ph': float(request.form['soil_ph']),
            'nitrogen_kg_ha': int(request.form['nitrogen_kg_ha']),
            'phosphorus_kg_ha': int(request.form['phosphorus_kg_ha']),
            'potassium_kg_ha': int(request.form['potassium_kg_ha']),
            'annual_rainfall_mm': int(request.form['annual_rainfall_mm']),
            'avg_temp_c': float(request.form['avg_temp_c']),
            'avg_humidity_pct': int(request.form['avg_humidity_pct']),
            'irrigation_type': request.form['irrigation_type'],
            'previous_crop': request.form['previous_crop'],
            'farm_size_ha': float(request.form['farm_size_ha']),
            'sowing_month': request.form['sowing_month'],
            'harvesting_month': request.form['harvesting_month']
        }
        
        # Make prediction
        crop_pred, yield_pred, crop_probabilities = crop_service.make_prediction(input_data)
        
        if crop_pred is None:
            flash(f'Prediction failed: {crop_probabilities}', 'error')
            return redirect(url_for('index'))
        
        # Calculate additional insights
        confidence = max(crop_probabilities.values())
        
        # Yield category
        if yield_pred > 50:
            yield_category = "High"
        elif yield_pred > 10:
            yield_category = "Medium"
        else:
            yield_category = "Low"
        
        # Expected revenue (simplified)
        revenue_per_tonne = {
            'Ganna': 3000, 'Sabziyaan': 15000, 'Rice': 2000, 
            'Makka': 1800, 'Cotton': 5000, 'Dal': 4000, 
            'Moongfali': 3500, 'Wheat': 2200
        }
        expected_revenue = yield_pred * revenue_per_tonne.get(crop_pred, 2500)
        
        # Create probability chart data
        chart_data = {
            'crops': list(crop_probabilities.keys()),
            'probabilities': list(crop_probabilities.values())
        }
        
        # Create Plotly chart
        fig = go.Figure(data=[
            go.Bar(
                x=chart_data['probabilities'],
                y=chart_data['crops'],
                orientation='h',
                marker_color='green'
            )
        ])
        fig.update_layout(
            title='Crop Recommendation Confidence',
            xaxis_title='Probability',
            yaxis_title='Crops',
            height=400
        )
        chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
        
        return render_template('results.html',
                             crop_pred=crop_pred,
                             yield_pred=yield_pred,
                             confidence=confidence,
                             yield_category=yield_category,
                             expected_revenue=expected_revenue,
                             crop_probabilities=crop_probabilities,
                             chart_json=chart_json,
                             input_data=input_data)
        
    except Exception as e:
        flash(f'Error processing request: {str(e)}', 'error')
        return redirect(url_for('index'))

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for prediction"""
    try:
        # Get JSON data
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Make prediction
        crop_pred, yield_pred, crop_probabilities = crop_service.make_prediction(data)
        
        if crop_pred is None:
            return jsonify({'error': crop_probabilities}), 500
        
        return jsonify({
            'recommended_crop': crop_pred,
            'expected_yield': yield_pred,
            'confidence': max(crop_probabilities.values()),
            'probabilities': crop_probabilities,
            'status': 'success'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'models_loaded': crop_service.models_loaded,
        'service': 'Crop Recommendation System'
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)