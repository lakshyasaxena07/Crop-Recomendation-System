#!/usr/bin/env python3
"""
Unit Tests for Web Application
==============================

Comprehensive testing for Streamlit web application components,
user input validation, and prediction functionality.

Author: Test Suite
Date: 2025-09-15
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os
from unittest.mock import Mock, patch, MagicMock
import joblib
import streamlit as st

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.web_app.app import CropRecommendationApp

class TestCropRecommendationApp:
    """Test suite for CropRecommendationApp class"""
    
    @pytest.fixture
    def app_instance(self):
        """Create app instance for testing"""
        return CropRecommendationApp()
    
    @pytest.fixture
    def mock_models(self):
        """Create mock models for testing"""
        mock_preprocessor = Mock()
        mock_crop_encoder = Mock()
        mock_classifier = Mock()
        mock_regressor = Mock()
        
        # Configure mock returns
        mock_crop_encoder.classes_ = ['Cotton', 'Dal', 'Ganna', 'Makka', 'Moongfali', 'Rice', 'Sabziyaan', 'Wheat']
        mock_classifier.predict.return_value = [3]  # Makka
        mock_classifier.predict_proba.return_value = [[0.1, 0.1, 0.1, 0.6, 0.05, 0.05, 0.05, 0.05]]
        mock_regressor.predict.return_value = [5.5]
        mock_crop_encoder.inverse_transform.return_value = ['Makka']
        
        return {
            'preprocessor': mock_preprocessor,
            'crop_encoder': mock_crop_encoder,
            'classifier': mock_classifier,
            'regressor': mock_regressor
        }
    
    def test_app_initialization(self, app_instance):
        """Test app initialization"""
        assert app_instance.models_loaded == False
        assert app_instance.preprocessor is None
        assert app_instance.crop_encoder is None
        assert app_instance.classifier is None
        assert app_instance.regressor is None
    
    @patch('joblib.load')
    def test_load_models_success(self, mock_joblib_load, app_instance, mock_models):
        """Test successful model loading"""
        # Configure mock to return different objects for different files
        def side_effect(filename):
            if 'preprocessor' in filename:
                return mock_models['preprocessor']
            elif 'crop_encoder' in filename:
                return mock_models['crop_encoder']
            elif 'classifier' in filename:
                return mock_models['classifier']
            elif 'regressor' in filename:
                return mock_models['regressor']
            elif 'feature_names' in filename:
                return {'all_features': ['feature1', 'feature2']}
            return Mock()
        
        mock_joblib_load.side_effect = side_effect
        
        # Test model loading
        result = app_instance.load_models()
        
        assert result == True
        assert app_instance.models_loaded == True
        assert app_instance.preprocessor is not None
        assert app_instance.crop_encoder is not None
    
    @patch('joblib.load')
    def test_load_models_failure(self, mock_joblib_load, app_instance):
        """Test model loading failure"""
        # Configure mock to raise exception
        mock_joblib_load.side_effect = FileNotFoundError("Model file not found")
        
        # Test model loading failure
        result = app_instance.load_models()
        
        assert result == False
        assert app_instance.models_loaded == False
    
    def test_create_input_form_structure(self, app_instance):
        """Test input form creates correct data structure"""
        # Mock Streamlit components
        with patch('streamlit.sidebar.selectbox') as mock_selectbox, \
             patch('streamlit.sidebar.slider') as mock_slider, \
             patch('streamlit.sidebar.number_input') as mock_number_input, \
             patch('streamlit.sidebar.subheader') as mock_subheader:
            
            # Configure mock returns
            mock_selectbox.side_effect = ['Punjab', 'Alluvial', 'Canal', 'Wheat', 'June', 'October']
            mock_slider.side_effect = [6.5, 25.0, 60]
            mock_number_input.side_effect = [200, 50, 200, 1000, 2.0]
            
            # Call method
            input_data = app_instance.create_input_form()
            
            # Check structure
            expected_keys = [
                'state', 'soil_type', 'soil_ph', 'nitrogen_kg_ha', 'phosphorus_kg_ha',
                'potassium_kg_ha', 'annual_rainfall_mm', 'avg_temp_c', 'avg_humidity_pct',
                'irrigation_type', 'previous_crop', 'farm_size_ha', 'sowing_month', 'harvesting_month'
            ]
            
            for key in expected_keys:
                assert key in input_data, f"Key {key} missing from input data"
    
    def test_feature_engineering(self, app_instance):
        """Test feature engineering functionality"""
        # Sample input data
        input_data = {
            'state': 'Punjab',
            'soil_type': 'Alluvial',
            'soil_ph': 6.5,
            'nitrogen_kg_ha': 200,
            'phosphorus_kg_ha': 50,
            'potassium_kg_ha': 200,
            'annual_rainfall_mm': 800,
            'avg_temp_c': 25.0,
            'avg_humidity_pct': 60,
            'irrigation_type': 'Canal',
            'previous_crop': 'Wheat',
            'farm_size_ha': 2.5,
            'sowing_month': 'June',
            'harvesting_month': 'October'
        }
        
        # Apply feature engineering
        df_engineered = app_instance.engineer_features(input_data)
        
        # Check that new features are created
        expected_features = [
            'sowing_season', 'harvesting_season', 'N_P_ratio', 'N_K_ratio',
            'P_K_ratio', 'total_npk', 'temp_humidity_index', 'rainfall_category',
            'ph_category', 'farm_size_category'
        ]
        
        for feature in expected_features:
            assert feature in df_engineered.columns, f"Feature {feature} not created"
        
        # Check specific calculations
        assert df_engineered['N_P_ratio'].iloc[0] == 200 / (50 + 1)
        assert df_engineered['total_npk'].iloc[0] == 200 + 50 + 200
        assert df_engineered['temp_humidity_index'].iloc[0] == 25.0 * 60 / 100
    
    def test_seasonal_mapping(self, app_instance):
        """Test seasonal mapping correctness"""
        test_cases = [
            ('June', 'Summer'),
            ('July', 'Monsoon'),
            ('December', 'Winter'),
            ('March', 'Spring'),
            ('Continuous', 'Continuous')
        ]
        
        for month, expected_season in test_cases:
            input_data = {
                'sowing_month': month,
                'harvesting_month': month,
                # Add other required fields with dummy values
                'state': 'Punjab', 'soil_type': 'Alluvial', 'soil_ph': 6.5,
                'nitrogen_kg_ha': 200, 'phosphorus_kg_ha': 50, 'potassium_kg_ha': 200,
                'annual_rainfall_mm': 800, 'avg_temp_c': 25.0, 'avg_humidity_pct': 60,
                'irrigation_type': 'Canal', 'previous_crop': 'Wheat', 'farm_size_ha': 2.5
            }
            
            df_engineered = app_instance.engineer_features(input_data)
            
            assert df_engineered['sowing_season'].iloc[0] == expected_season
            assert df_engineered['harvesting_season'].iloc[0] == expected_season
    
    def test_categorical_feature_creation(self, app_instance):
        """Test categorical feature binning"""
        # Test different ranges
        test_cases = [
            # rainfall_category tests
            ({'annual_rainfall_mm': 300}, 'rainfall_category', 'Low'),
            ({'annual_rainfall_mm': 800}, 'rainfall_category', 'Medium'),
            ({'annual_rainfall_mm': 1200}, 'rainfall_category', 'High'),
            ({'annual_rainfall_mm': 2000}, 'rainfall_category', 'Very_High'),
            
            # ph_category tests
            ({'soil_ph': 5.5}, 'ph_category', 'Acidic'),
            ({'soil_ph': 6.5}, 'ph_category', 'Slightly_Acidic'),
            ({'soil_ph': 7.0}, 'ph_category', 'Neutral'),
            ({'soil_ph': 7.5}, 'ph_category', 'Alkaline'),
            
            # farm_size_category tests
            ({'farm_size_ha': 1.5}, 'farm_size_category', 'Small'),
            ({'farm_size_ha': 3.0}, 'farm_size_category', 'Medium'),
            ({'farm_size_ha': 7.0}, 'farm_size_category', 'Large'),
            ({'farm_size_ha': 15.0}, 'farm_size_category', 'Very_Large'),
        ]
        
        base_input = {
            'state': 'Punjab', 'soil_type': 'Alluvial', 'soil_ph': 6.5,
            'nitrogen_kg_ha': 200, 'phosphorus_kg_ha': 50, 'potassium_kg_ha': 200,
            'annual_rainfall_mm': 800, 'avg_temp_c': 25.0, 'avg_humidity_pct': 60,
            'irrigation_type': 'Canal', 'previous_crop': 'Wheat', 'farm_size_ha': 2.5,
            'sowing_month': 'June', 'harvesting_month': 'October'
        }
        
        for update_dict, feature_name, expected_value in test_cases:
            input_data = base_input.copy()
            input_data.update(update_dict)
            
            df_engineered = app_instance.engineer_features(input_data)
            actual_value = df_engineered[feature_name].iloc[0]
            
            assert actual_value == expected_value, f"Expected {expected_value}, got {actual_value} for {feature_name}"
    
    def test_make_prediction_success(self, app_instance, mock_models):
        """Test successful prediction making"""
        # Set up app with mock models
        app_instance.models_loaded = True
        app_instance.preprocessor = mock_models['preprocessor']
        app_instance.crop_encoder = mock_models['crop_encoder']
        app_instance.classifier = mock_models['classifier']
        app_instance.regressor = mock_models['regressor']
        app_instance.feature_names = {'all_features': ['feature1', 'feature2']}
        
        # Mock preprocessor transform
        mock_models['preprocessor'].transform.return_value = np.array([[1, 2, 3, 4, 5]])
        
        # Sample input data
        input_data = {
            'state': 'Punjab', 'soil_type': 'Alluvial', 'soil_ph': 6.5,
            'nitrogen_kg_ha': 200, 'phosphorus_kg_ha': 50, 'potassium_kg_ha': 200,
            'annual_rainfall_mm': 800, 'avg_temp_c': 25.0, 'avg_humidity_pct': 60,
            'irrigation_type': 'Canal', 'previous_crop': 'Wheat', 'farm_size_ha': 2.5,
            'sowing_month': 'June', 'harvesting_month': 'October'
        }
        
        # Make prediction
        crop_pred, yield_pred, crop_probabilities = app_instance.make_prediction(input_data)
        
        # Check results
        assert crop_pred == 'Makka'
        assert yield_pred == 5.5
        assert isinstance(crop_probabilities, dict)
        assert len(crop_probabilities) == 8  # 8 crop classes
        assert all(0 <= prob <= 1 for prob in crop_probabilities.values())
    
    def test_make_prediction_models_not_loaded(self, app_instance):
        """Test prediction when models are not loaded"""
        # Ensure models are not loaded
        app_instance.models_loaded = False
        
        input_data = {'dummy': 'data'}
        
        # Make prediction
        crop_pred, yield_pred, error_msg = app_instance.make_prediction(input_data)
        
        # Check that error is returned
        assert crop_pred is None
        assert yield_pred is None
        assert "Models not loaded" in error_msg

class TestInputValidation:
    """Test input validation and edge cases"""
    
    def test_input_ranges_validation(self):
        """Test validation of input parameter ranges"""
        # Define valid ranges based on the application
        valid_ranges = {
            'soil_ph': (5.0, 8.0),
            'nitrogen_kg_ha': (10, 500),
            'phosphorus_kg_ha': (5, 100),
            'potassium_kg_ha': (10, 400),
            'annual_rainfall_mm': (150, 3000),
            'avg_temp_c': (10.0, 40.0),
            'avg_humidity_pct': (20, 100),
            'farm_size_ha': (0.1, 20.0)
        }
        
        # Test boundary values
        for param, (min_val, max_val) in valid_ranges.items():
            # Test minimum boundary
            assert min_val >= 0 or param in ['avg_temp_c'], f"Invalid minimum for {param}"
            
            # Test maximum boundary
            assert max_val > min_val, f"Invalid range for {param}"
    
    def test_categorical_input_validation(self):
        """Test validation of categorical inputs"""
        valid_categories = {
            'soil_type': ['Alluvial', 'Black (Vertisol)', 'Laterite', 'Loamy', 'Red', 'Sandy'],
            'irrigation_type': ['Canal', 'Drip', 'Groundwater', 'Mixed', 'Rainfed', 'Sprinkler'],
            'previous_crop': ['Cotton', 'Dal', 'Fallow', 'Ganna', 'Makka', 'Moongfali', 'Rice', 'Sarson', 'Wheat'],
            'sowing_month': ['January', 'February', 'March', 'April', 'May', 'June',
                           'July', 'August', 'September', 'October', 'November', 'December'],
            'harvesting_month': ['January', 'February', 'March', 'April', 'May', 'June',
                               'July', 'August', 'September', 'October', 'November', 'December', 'Continuous']
        }
        
        for category, valid_values in valid_categories.items():
            assert len(valid_values) > 0, f"No valid values for {category}"
            assert len(set(valid_values)) == len(valid_values), f"Duplicate values in {category}"
    
    def test_extreme_input_handling(self):
        """Test handling of extreme but valid inputs"""
        app = CropRecommendationApp()
        
        # Extreme but valid input values
        extreme_inputs = {
            'state': 'Rajasthan', 'soil_type': 'Sandy', 'soil_ph': 8.0,  # High pH (alkaline)
            'nitrogen_kg_ha': 10, 'phosphorus_kg_ha': 5, 'potassium_kg_ha': 10,  # Minimum nutrients
            'annual_rainfall_mm': 150, 'avg_temp_c': 40.0, 'avg_humidity_pct': 20,  # Desert conditions
            'irrigation_type': 'Drip', 'previous_crop': 'Fallow', 'farm_size_ha': 0.1,  # Small farm
            'sowing_month': 'April', 'harvesting_month': 'July'  # Hot season crop
        }
        
        # Apply feature engineering
        try:
            df_engineered = app.engineer_features(extreme_inputs)
            
            # Check that no NaN values are created
            assert not df_engineered.isnull().any().any(), "NaN values created with extreme inputs"
            
            # Check that ratios are computed correctly even with small denominators
            assert df_engineered['N_P_ratio'].iloc[0] == 10 / (5 + 1)
            assert df_engineered['total_npk'].iloc[0] == 25  # 10 + 5 + 10
            
        except Exception as e:
            pytest.fail(f"Feature engineering failed with extreme inputs: {str(e)}")

class TestPredictionAccuracy:
    """Test prediction accuracy and consistency"""
    
    def test_prediction_consistency(self):
        """Test that identical inputs produce identical outputs"""
        app = CropRecommendationApp()
        
        # Set up mock models for consistency
        app.models_loaded = True
        app.preprocessor = Mock()
        app.crop_encoder = Mock()
        app.classifier = Mock()
        app.regressor = Mock()
        app.feature_names = {'all_features': ['feature1', 'feature2']}
        
        # Configure mocks for consistent output
        app.preprocessor.transform.return_value = np.array([[1, 2, 3, 4, 5]])
        app.classifier.predict.return_value = [3]
        app.classifier.predict_proba.return_value = [[0.1, 0.1, 0.1, 0.6, 0.05, 0.05, 0.05, 0.05]]
        app.regressor.predict.return_value = [5.5]
        app.crop_encoder.inverse_transform.return_value = ['Makka']
        app.crop_encoder.classes_ = ['Cotton', 'Dal', 'Ganna', 'Makka', 'Moongfali', 'Rice', 'Sabziyaan', 'Wheat']
        
        # Identical input data
        input_data = {
            'state': 'Punjab', 'soil_type': 'Alluvial', 'soil_ph': 6.5,
            'nitrogen_kg_ha': 200, 'phosphorus_kg_ha': 50, 'potassium_kg_ha': 200,
            'annual_rainfall_mm': 800, 'avg_temp_c': 25.0, 'avg_humidity_pct': 60,
            'irrigation_type': 'Canal', 'previous_crop': 'Wheat', 'farm_size_ha': 2.5,
            'sowing_month': 'June', 'harvesting_month': 'October'
        }
        
        # Make multiple predictions
        results = []
        for _ in range(3):
            crop_pred, yield_pred, crop_probabilities = app.make_prediction(input_data.copy())
            results.append((crop_pred, yield_pred, crop_probabilities))
        
        # Check consistency
        first_result = results[0]
        for result in results[1:]:
            assert result[0] == first_result[0], "Inconsistent crop predictions"
            assert result[1] == first_result[1], "Inconsistent yield predictions"
            assert result[2] == first_result[2], "Inconsistent probability predictions"
    
    def test_probability_distribution_validity(self):
        """Test that probability distributions are valid"""
        app = CropRecommendationApp()
        
        # Mock setup
        app.models_loaded = True
        app.preprocessor = Mock()
        app.crop_encoder = Mock()
        app.classifier = Mock()
        app.regressor = Mock()
        app.feature_names = {'all_features': ['feature1', 'feature2']}
        
        # Configure realistic probability distribution
        probabilities = [0.05, 0.1, 0.15, 0.4, 0.1, 0.05, 0.1, 0.05]  # Sums to 1.0
        app.preprocessor.transform.return_value = np.array([[1, 2, 3, 4, 5]])
        app.classifier.predict.return_value = [3]
        app.classifier.predict_proba.return_value = [probabilities]
        app.regressor.predict.return_value = [5.5]
        app.crop_encoder.inverse_transform.return_value = ['Makka']
        app.crop_encoder.classes_ = ['Cotton', 'Dal', 'Ganna', 'Makka', 'Moongfali', 'Rice', 'Sabziyaan', 'Wheat']
        
        input_data = {
            'state': 'Punjab', 'soil_type': 'Alluvial', 'soil_ph': 6.5,
            'nitrogen_kg_ha': 200, 'phosphorus_kg_ha': 50, 'potassium_kg_ha': 200,
            'annual_rainfall_mm': 800, 'avg_temp_c': 25.0, 'avg_humidity_pct': 60,
            'irrigation_type': 'Canal', 'previous_crop': 'Wheat', 'farm_size_ha': 2.5,
            'sowing_month': 'June', 'harvesting_month': 'October'
        }
        
        crop_pred, yield_pred, crop_probabilities = app.make_prediction(input_data)
        
        # Validate probability distribution
        prob_values = list(crop_probabilities.values())
        
        # All probabilities should be between 0 and 1
        assert all(0 <= p <= 1 for p in prob_values), "Invalid probability values"
        
        # Probabilities should sum to approximately 1
        prob_sum = sum(prob_values)
        assert abs(prob_sum - 1.0) < 0.01, f"Probabilities don't sum to 1: {prob_sum}"
        
        # Should have 8 crop probabilities
        assert len(crop_probabilities) == 8, "Incorrect number of crop probabilities"

class TestPerformanceAndScalability:
    """Test performance and scalability of web app components"""
    
    def test_feature_engineering_performance(self):
        """Test feature engineering performance with multiple inputs"""
        import time
        
        app = CropRecommendationApp()
        
        # Sample input data
        input_data = {
            'state': 'Punjab', 'soil_type': 'Alluvial', 'soil_ph': 6.5,
            'nitrogen_kg_ha': 200, 'phosphorus_kg_ha': 50, 'potassium_kg_ha': 200,
            'annual_rainfall_mm': 800, 'avg_temp_c': 25.0, 'avg_humidity_pct': 60,
            'irrigation_type': 'Canal', 'previous_crop': 'Wheat', 'farm_size_ha': 2.5,
            'sowing_month': 'June', 'harvesting_month': 'October'
        }
        
        # Time feature engineering
        start_time = time.time()
        
        for _ in range(100):  # Process 100 inputs
            df_engineered = app.engineer_features(input_data)
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        # Should process 100 inputs in less than 1 second
        assert processing_time < 1.0, f"Feature engineering too slow: {processing_time} seconds"
    
    def test_memory_efficiency(self):
        """Test memory usage of app components"""
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # Create app and perform operations
        app = CropRecommendationApp()
        
        input_data = {
            'state': 'Punjab', 'soil_type': 'Alluvial', 'soil_ph': 6.5,
            'nitrogen_kg_ha': 200, 'phosphorus_kg_ha': 50, 'potassium_kg_ha': 200,
            'annual_rainfall_mm': 800, 'avg_temp_c': 25.0, 'avg_humidity_pct': 60,
            'irrigation_type': 'Canal', 'previous_crop': 'Wheat', 'farm_size_ha': 2.5,
            'sowing_month': 'June', 'harvesting_month': 'October'
        }
        
        # Process multiple inputs
        for _ in range(50):
            df_engineered = app.engineer_features(input_data)
        
        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_increase = final_memory - initial_memory
        
        # Memory increase should be reasonable (less than 50MB)
        assert memory_increase < 50, f"Memory usage too high: {memory_increase} MB"

if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])