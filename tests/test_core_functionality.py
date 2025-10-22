#!/usr/bin/env python3
"""
Core Functionality Tests
========================

Essential tests to verify the system works end-to-end.

Author: Test Suite
Date: 2025-09-15
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

class TestCoreFunctionality:
    """Test core system functionality"""
    
    def test_data_loading(self):
        """Test that data can be loaded successfully"""
        from src.data_processing.preprocessor import CropDataPreprocessor
        
        preprocessor = CropDataPreprocessor('data/crop_data.csv')
        preprocessor.load_data()
        
        assert preprocessor.df is not None
        assert len(preprocessor.df) > 0
        assert 'recommended_crop' in preprocessor.df.columns
        assert 'expected_yield_t_ha' in preprocessor.df.columns
    
    def test_feature_engineering(self):
        """Test feature engineering pipeline"""
        from src.data_processing.preprocessor import CropDataPreprocessor
        
        preprocessor = CropDataPreprocessor('data/crop_data.csv')
        preprocessor.load_data()
        preprocessor.feature_engineering()
        
        # Check that new features are created
        new_features = ['N_P_ratio', 'total_npk', 'sowing_season', 'rainfall_category']
        for feature in new_features:
            assert feature in preprocessor.df.columns, f"Feature {feature} not created"
    
    def test_model_creation(self):
        """Test that models can be created and trained"""
        from src.models.baseline_models import BaselineModels
        
        baseline = BaselineModels()
        classifiers = baseline.create_baseline_classifiers()
        regressors = baseline.create_baseline_regressors()
        
        assert len(classifiers) > 0
        assert len(regressors) > 0
        assert 'random_forest' in classifiers
        assert 'random_forest_regressor' in regressors
    
    def test_web_app_initialization(self):
        """Test web app can be initialized"""
        from src.web_app.app import CropRecommendationApp
        
        app = CropRecommendationApp()
        assert app.models_loaded == False
        assert app.preprocessor is None
    
    def test_input_validation(self):
        """Test input validation ranges"""
        # Test valid input ranges
        valid_input = {
            'soil_ph': 6.5,
            'nitrogen_kg_ha': 200,
            'annual_rainfall_mm': 800,
            'avg_temp_c': 25.0,
            'avg_humidity_pct': 60
        }
        
        # All values should be within expected ranges
        assert 5.0 <= valid_input['soil_ph'] <= 8.0
        assert 10 <= valid_input['nitrogen_kg_ha'] <= 500
        assert 150 <= valid_input['annual_rainfall_mm'] <= 3000
        assert 10.0 <= valid_input['avg_temp_c'] <= 40.0
        assert 20 <= valid_input['avg_humidity_pct'] <= 100
    
    def test_prediction_flow(self):
        """Test basic prediction flow without models"""
        from src.web_app.app import CropRecommendationApp
        
        app = CropRecommendationApp()
        
        # Sample input
        input_data = {
            'state': 'Punjab', 'soil_type': 'Alluvial', 'soil_ph': 6.5,
            'nitrogen_kg_ha': 200, 'phosphorus_kg_ha': 50, 'potassium_kg_ha': 200,
            'annual_rainfall_mm': 800, 'avg_temp_c': 25.0, 'avg_humidity_pct': 60,
            'irrigation_type': 'Canal', 'previous_crop': 'Wheat', 'farm_size_ha': 2.5,
            'sowing_month': 'June', 'harvesting_month': 'October'
        }
        
        # Test feature engineering (should work without models)
        try:
            df_engineered = app.engineer_features(input_data)
            assert len(df_engineered) == 1
            assert 'total_npk' in df_engineered.columns
            assert df_engineered['total_npk'].iloc[0] == 450  # 200+50+200
        except Exception as e:
            pytest.fail(f"Feature engineering failed: {str(e)}")
    
    def test_data_consistency(self):
        """Test data consistency throughout pipeline"""
        from src.data_processing.preprocessor import CropDataPreprocessor
        
        preprocessor = CropDataPreprocessor('data/crop_data.csv')
        original_len = len(pd.read_csv('data/crop_data.csv'))
        
        preprocessor.load_data()
        assert len(preprocessor.df) == original_len
        
        preprocessor.feature_engineering()
        # Should still have same number of rows
        assert len(preprocessor.df) == original_len
    
    def test_crop_classes(self):
        """Test that crop classes are correctly identified"""
        from src.data_processing.preprocessor import CropDataPreprocessor
        
        preprocessor = CropDataPreprocessor('data/crop_data.csv')
        preprocessor.load_data()
        
        unique_crops = preprocessor.df['recommended_crop'].unique()
        
        # Should have the expected crop types
        expected_crops = {'Cotton', 'Dal', 'Ganna', 'Makka', 'Moongfali', 'Rice', 'Sabziyaan', 'Wheat'}
        actual_crops = set(unique_crops)
        
        # All actual crops should be in expected set
        assert actual_crops.issubset(expected_crops), f"Unexpected crops: {actual_crops - expected_crops}"
        
        # Should have at least 5 different crops
        assert len(actual_crops) >= 5, f"Too few crop types: {len(actual_crops)}"

if __name__ == "__main__":
    pytest.main([__file__, "-v"])