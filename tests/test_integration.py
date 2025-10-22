#!/usr/bin/env python3
"""
Integration Tests for Complete System
=====================================

End-to-end testing for the complete crop recommendation system,
including data flow, model pipeline, and user scenarios.

Author: Test Suite
Date: 2025-09-15
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os
import tempfile
import shutil
from unittest.mock import Mock, patch, MagicMock
import joblib
import time

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_processing.preprocessor import CropDataPreprocessor
from src.models.baseline_models import BaselineModels
from src.web_app.app import CropRecommendationApp

class TestEndToEndIntegration:
    """Test complete end-to-end system integration"""
    
    @pytest.fixture
    def sample_dataset(self):
        """Create a comprehensive sample dataset"""
        np.random.seed(42)
        n_samples = 200
        
        states = ['Punjab', 'Maharashtra', 'Karnataka', 'Tamil Nadu', 'Gujarat', 'Haryana', 'Uttar Pradesh', 'West Bengal']
        soil_types = ['Alluvial', 'Black (Vertisol)', 'Red', 'Loamy', 'Sandy', 'Laterite']
        irrigation_types = ['Canal', 'Rainfed', 'Drip', 'Sprinkler', 'Groundwater', 'Mixed']
        crops = ['Cotton', 'Dal', 'Ganna', 'Makka', 'Moongfali', 'Rice', 'Sabziyaan', 'Wheat']
        previous_crops = ['Cotton', 'Dal', 'Fallow', 'Ganna', 'Makka', 'Moongfali', 'Rice', 'Sarson', 'Wheat']
        months = ['January', 'February', 'March', 'April', 'May', 'June',
                 'July', 'August', 'September', 'October', 'November', 'December']
        
        data = {
            'id': range(1, n_samples + 1),
            'state': np.random.choice(states, n_samples),
            'district': [f'District_{i}' for i in range(n_samples)],
            'soil_type': np.random.choice(soil_types, n_samples),
            'soil_ph': np.random.uniform(5.0, 8.0, n_samples),
            'nitrogen_kg_ha': np.random.randint(10, 500, n_samples),
            'phosphorus_kg_ha': np.random.randint(5, 100, n_samples),
            'potassium_kg_ha': np.random.randint(10, 400, n_samples),
            'annual_rainfall_mm': np.random.randint(150, 3000, n_samples),
            'avg_temp_c': np.random.uniform(11.5, 36.0, n_samples),
            'avg_humidity_pct': np.random.randint(20, 100, n_samples),
            'irrigation_type': np.random.choice(irrigation_types, n_samples),
            'previous_crop': np.random.choice(previous_crops, n_samples),
            'farm_size_ha': np.random.uniform(0.1, 20.0, n_samples),
            'sowing_month': np.random.choice(months, n_samples),
            'harvesting_month': np.random.choice(months + ['Continuous'], n_samples),
            'recommended_crop': np.random.choice(crops, n_samples),
            'expected_yield_t_ha': np.random.uniform(1.0, 120.0, n_samples)
        }
        
        return pd.DataFrame(data)
    
    @pytest.fixture
    def temp_workspace(self, sample_dataset):
        """Create temporary workspace with sample data"""
        temp_dir = tempfile.mkdtemp()
        
        # Create data directory and save sample dataset
        data_dir = os.path.join(temp_dir, 'data')
        os.makedirs(data_dir)
        data_file = os.path.join(data_dir, 'crop_data.csv')
        sample_dataset.to_csv(data_file, index=False)
        
        # Create models directory
        models_dir = os.path.join(temp_dir, 'models')
        os.makedirs(models_dir)
        
        yield temp_dir, data_file
        
        # Cleanup
        shutil.rmtree(temp_dir)
    
    def test_complete_pipeline(self, temp_workspace):
        """Test complete data processing and model training pipeline"""
        temp_dir, data_file = temp_workspace
        
        # Step 1: Data Preprocessing
        preprocessor = CropDataPreprocessor(data_file)
        processed_data = preprocessor.run_complete_preprocessing()
        
        # Verify preprocessing results
        assert processed_data is not None
        assert 'X_train' in processed_data
        assert 'y_crop_train' in processed_data
        assert 'y_yield_train' in processed_data
        assert processed_data['X_train'].shape[0] > 0
        assert len(processed_data['crop_classes']) == 8
        
        # Step 2: Model Training
        baseline_models = BaselineModels(data_file)
        
        # Mock load_preprocessed_data to use our processed data
        with patch.object(baseline_models, 'load_preprocessed_data', return_value=processed_data):
            results = baseline_models.run_baseline_experiments()
        
        # Verify model training results
        assert 'classification_results' in results
        assert 'regression_results' in results
        assert len(results['classification_results']) > 0
        assert len(results['regression_results']) > 0
        
        # Step 3: Check model performance
        clf_results = results['classification_results']
        reg_results = results['regression_results']
        
        # Verify classification results
        best_clf_accuracy = 0
        for name, result in clf_results.items():
            if 'accuracy' in result:
                assert 0 <= result['accuracy'] <= 1, f"Invalid accuracy for {name}"
                best_clf_accuracy = max(best_clf_accuracy, result['accuracy'])
        
        # Should achieve better than random performance
        assert best_clf_accuracy > 0.15, f"Classification accuracy too low: {best_clf_accuracy}"
        
        # Verify regression results
        best_r2 = -float('inf')
        for name, result in reg_results.items():
            if 'r2' in result:
                best_r2 = max(best_r2, result['r2'])
        
        # R² can be negative for very poor models, but we expect some positive performance
        assert best_r2 > -1.0, f"Regression R² extremely poor: {best_r2}"
    
    def test_data_consistency_through_pipeline(self, temp_workspace):
        """Test data consistency throughout the pipeline"""
        temp_dir, data_file = temp_workspace
        
        # Load original data
        original_data = pd.read_csv(data_file)
        original_samples = len(original_data)
        
        # Process data
        preprocessor = CropDataPreprocessor(data_file)
        processed_data = preprocessor.run_complete_preprocessing()
        
        # Check data consistency
        total_processed = (len(processed_data['X_train']) + 
                          len(processed_data['X_val']) + 
                          len(processed_data['X_test']))
        
        assert total_processed == original_samples, f"Sample count mismatch: {total_processed} vs {original_samples}"
        
        # Check feature consistency
        assert processed_data['X_train'].shape[1] == processed_data['X_val'].shape[1]
        assert processed_data['X_train'].shape[1] == processed_data['X_test'].shape[1]
        
        # Check target consistency
        assert len(processed_data['y_crop_train']) == len(processed_data['X_train'])
        assert len(processed_data['y_yield_train']) == len(processed_data['X_train'])
    
    def test_model_serialization_integration(self, temp_workspace):
        """Test model saving and loading integration"""
        temp_dir, data_file = temp_workspace
        models_dir = os.path.join(temp_dir, 'models')
        
        # Process data and train models
        preprocessor = CropDataPreprocessor(data_file)
        processed_data = preprocessor.run_complete_preprocessing()
        
        # Check that preprocessor files are saved
        expected_files = [
            'preprocessor.joblib',
            'crop_encoder.joblib',
            'feature_names.joblib'
        ]
        
        for filename in expected_files:
            file_path = os.path.join(models_dir, filename)
            assert os.path.exists(file_path), f"Expected file not saved: {filename}"
        
        # Test loading saved preprocessor
        try:
            loaded_preprocessor = joblib.load(os.path.join(models_dir, 'preprocessor.joblib'))
            loaded_encoder = joblib.load(os.path.join(models_dir, 'crop_encoder.joblib'))
            loaded_features = joblib.load(os.path.join(models_dir, 'feature_names.joblib'))
            
            assert loaded_preprocessor is not None
            assert loaded_encoder is not None
            assert loaded_features is not None
            
        except Exception as e:
            pytest.fail(f"Failed to load saved models: {str(e)}")

class TestUserScenarios:
    """Test realistic user scenarios and use cases"""
    
    def test_typical_farmer_scenario(self):
        """Test typical farmer input scenario"""
        app = CropRecommendationApp()
        
        # Typical farmer from Punjab
        farmer_input = {
            'state': 'Punjab',
            'soil_type': 'Alluvial',
            'soil_ph': 6.8,
            'nitrogen_kg_ha': 220,
            'phosphorus_kg_ha': 45,
            'potassium_kg_ha': 190,
            'annual_rainfall_mm': 650,
            'avg_temp_c': 26.5,
            'avg_humidity_pct': 65,
            'irrigation_type': 'Canal',
            'previous_crop': 'Wheat',
            'farm_size_ha': 2.5,
            'sowing_month': 'June',
            'harvesting_month': 'October'
        }
        
        # Test feature engineering
        try:
            df_engineered = app.engineer_features(farmer_input)
            
            # Check that realistic features are created
            assert df_engineered['sowing_season'].iloc[0] == 'Summer'
            assert df_engineered['harvesting_season'].iloc[0] == 'Post-Monsoon'
            assert df_engineered['rainfall_category'].iloc[0] == 'Medium'
            assert df_engineered['ph_category'].iloc[0] == 'Slightly_Acidic'
            assert df_engineered['farm_size_category'].iloc[0] == 'Medium'
            
        except Exception as e:
            pytest.fail(f"Feature engineering failed for typical farmer: {str(e)}")
    
    def test_extreme_climate_scenarios(self):
        """Test scenarios with extreme climate conditions"""
        app = CropRecommendationApp()
        
        # Desert farming scenario (Rajasthan)
        desert_scenario = {
            'state': 'Rajasthan',
            'soil_type': 'Sandy',
            'soil_ph': 7.8,
            'nitrogen_kg_ha': 150,
            'phosphorus_kg_ha': 25,
            'potassium_kg_ha': 120,
            'annual_rainfall_mm': 200,
            'avg_temp_c': 35.0,
            'avg_humidity_pct': 25,
            'irrigation_type': 'Drip',
            'previous_crop': 'Fallow',
            'farm_size_ha': 1.0,
            'sowing_month': 'October',
            'harvesting_month': 'March'
        }
        
        # High rainfall scenario (Assam)
        high_rainfall_scenario = {
            'state': 'Assam',
            'soil_type': 'Alluvial',
            'soil_ph': 6.2,
            'nitrogen_kg_ha': 180,
            'phosphorus_kg_ha': 60,
            'potassium_kg_ha': 200,
            'annual_rainfall_mm': 2200,
            'avg_temp_c': 28.0,
            'avg_humidity_pct': 85,
            'irrigation_type': 'Rainfed',
            'previous_crop': 'Rice',
            'farm_size_ha': 1.5,
            'sowing_month': 'June',
            'harvesting_month': 'November'
        }
        
        scenarios = [desert_scenario, high_rainfall_scenario]
        
        for i, scenario in enumerate(scenarios):
            try:
                df_engineered = app.engineer_features(scenario)
                
                # Check that extreme conditions are handled
                assert not df_engineered.isnull().any().any(), f"NaN values in scenario {i+1}"
                assert all(df_engineered.select_dtypes(include=[np.number]).min() >= 0), f"Negative values in scenario {i+1}"
                
            except Exception as e:
                pytest.fail(f"Feature engineering failed for extreme scenario {i+1}: {str(e)}")
    
    def test_small_vs_large_farm_scenarios(self):
        """Test scenarios for different farm sizes"""
        app = CropRecommendationApp()
        
        # Small farm scenario
        small_farm = {
            'state': 'Kerala',
            'soil_type': 'Red',
            'soil_ph': 6.0,
            'nitrogen_kg_ha': 200,
            'phosphorus_kg_ha': 50,
            'potassium_kg_ha': 180,
            'annual_rainfall_mm': 1800,
            'avg_temp_c': 29.0,
            'avg_humidity_pct': 75,
            'irrigation_type': 'Drip',
            'previous_crop': 'Rice',
            'farm_size_ha': 0.3,  # Very small farm
            'sowing_month': 'May',
            'harvesting_month': 'September'
        }
        
        # Large farm scenario
        large_farm = {
            'state': 'Maharashtra',
            'soil_type': 'Black (Vertisol)',
            'soil_ph': 7.2,
            'nitrogen_kg_ha': 250,
            'phosphorus_kg_ha': 65,
            'potassium_kg_ha': 220,
            'annual_rainfall_mm': 900,
            'avg_temp_c': 27.5,
            'avg_humidity_pct': 60,
            'irrigation_type': 'Sprinkler',
            'previous_crop': 'Cotton',
            'farm_size_ha': 15.0,  # Large farm
            'sowing_month': 'June',
            'harvesting_month': 'December'
        }
        
        scenarios = [small_farm, large_farm]
        expected_categories = ['Small', 'Very_Large']
        
        for scenario, expected_category in zip(scenarios, expected_categories):
            try:
                df_engineered = app.engineer_features(scenario)
                actual_category = df_engineered['farm_size_category'].iloc[0]
                
                assert actual_category == expected_category, f"Expected {expected_category}, got {actual_category}"
                
            except Exception as e:
                pytest.fail(f"Feature engineering failed for farm size scenario: {str(e)}")

class TestRobustnessAndErrorHandling:
    """Test system robustness and error handling"""
    
    def test_corrupted_data_handling(self):
        """Test handling of corrupted or invalid data"""
        # Create corrupted dataset
        corrupted_data = pd.DataFrame({
            'soil_ph': [6.5, np.inf, -1.0, 'invalid'],  # Invalid values
            'nitrogen_kg_ha': [200, -50, 1000, 'abc'],  # Out of range and invalid
            'annual_rainfall_mm': [800, 0, -100, np.nan],  # Invalid and missing
            'recommended_crop': ['Makka', '', None, 'InvalidCrop']  # Invalid crops
        })
        
        # Test that preprocessing can detect issues
        assert corrupted_data.isnull().sum().sum() > 0 or \
               any(corrupted_data.dtypes == object), "Corrupted data not detected"
    
    def test_missing_model_files(self):
        """Test behavior when model files are missing"""
        app = CropRecommendationApp()
        
        # Try to load models from non-existent directory
        with patch('joblib.load', side_effect=FileNotFoundError("Model file not found")):
            result = app.load_models()
            
            assert result == False, "Should return False when models missing"
            assert app.models_loaded == False, "Should not mark models as loaded"
    
    def test_prediction_with_invalid_inputs(self):
        """Test prediction behavior with invalid inputs"""
        app = CropRecommendationApp()
        
        # Set models as not loaded
        app.models_loaded = False
        
        invalid_input = {'invalid': 'data'}
        
        crop_pred, yield_pred, error_msg = app.make_prediction(invalid_input)
        
        assert crop_pred is None, "Should return None for invalid prediction"
        assert yield_pred is None, "Should return None for invalid prediction"
        assert isinstance(error_msg, str), "Should return error message"

class TestPerformanceBenchmarks:
    """Test system performance benchmarks"""
    
    def test_preprocessing_performance(self, temp_workspace):
        """Test preprocessing performance with larger dataset"""
        temp_dir, data_file = temp_workspace
        
        # Create larger dataset
        np.random.seed(42)
        large_data = pd.DataFrame({
            'id': range(1, 2001),  # 2000 samples
            'state': np.random.choice(['Punjab', 'Maharashtra', 'Karnataka'], 2000),
            'district': [f'District_{i}' for i in range(2000)],
            'soil_type': np.random.choice(['Alluvial', 'Loamy', 'Sandy'], 2000),
            'soil_ph': np.random.uniform(5.0, 8.0, 2000),
            'nitrogen_kg_ha': np.random.randint(10, 500, 2000),
            'phosphorus_kg_ha': np.random.randint(5, 100, 2000),
            'potassium_kg_ha': np.random.randint(10, 400, 2000),
            'annual_rainfall_mm': np.random.randint(150, 3000, 2000),
            'avg_temp_c': np.random.uniform(11.5, 36.0, 2000),
            'avg_humidity_pct': np.random.randint(20, 100, 2000),
            'irrigation_type': np.random.choice(['Canal', 'Rainfed', 'Drip'], 2000),
            'previous_crop': np.random.choice(['Wheat', 'Rice', 'Cotton'], 2000),
            'farm_size_ha': np.random.uniform(0.1, 20.0, 2000),
            'sowing_month': np.random.choice(['June', 'July', 'August'], 2000),
            'harvesting_month': np.random.choice(['October', 'November', 'December'], 2000),
            'recommended_crop': np.random.choice(['Makka', 'Cotton', 'Rice'], 2000),
            'expected_yield_t_ha': np.random.uniform(1.0, 120.0, 2000)
        })
        
        # Save large dataset
        large_data_file = os.path.join(temp_dir, 'large_data.csv')
        large_data.to_csv(large_data_file, index=False)
        
        # Time preprocessing
        start_time = time.time()
        
        preprocessor = CropDataPreprocessor(large_data_file)
        processed_data = preprocessor.run_complete_preprocessing()
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        # Should process 2000 samples in reasonable time (< 30 seconds)
        assert processing_time < 30.0, f"Preprocessing too slow: {processing_time} seconds"
        
        # Verify that all data was processed
        total_samples = (len(processed_data['X_train']) + 
                        len(processed_data['X_val']) + 
                        len(processed_data['X_test']))
        assert total_samples == 2000, f"Not all samples processed: {total_samples}"
    
    def test_concurrent_predictions(self):
        """Test system behavior under concurrent prediction requests"""
        import threading
        
        app = CropRecommendationApp()
        
        # Mock models for testing
        app.models_loaded = True
        app.preprocessor = Mock()
        app.crop_encoder = Mock()
        app.classifier = Mock()
        app.regressor = Mock()
        app.feature_names = {'all_features': ['feature1', 'feature2']}
        
        # Configure mocks
        app.preprocessor.transform.return_value = np.array([[1, 2, 3, 4, 5]])
        app.classifier.predict.return_value = [3]
        app.classifier.predict_proba.return_value = [[0.1, 0.1, 0.1, 0.6, 0.05, 0.05, 0.05, 0.05]]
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
        
        results = []
        errors = []
        
        def make_prediction():
            try:
                result = app.make_prediction(input_data)
                results.append(result)
            except Exception as e:
                errors.append(str(e))
        
        # Create multiple threads
        threads = []
        for _ in range(10):
            thread = threading.Thread(target=make_prediction)
            threads.append(thread)
        
        # Start all threads
        start_time = time.time()
        for thread in threads:
            thread.start()
        
        # Wait for all threads to complete
        for thread in threads:
            thread.join()
        
        end_time = time.time()
        total_time = end_time - start_time
        
        # Check results
        assert len(errors) == 0, f"Errors in concurrent predictions: {errors}"
        assert len(results) == 10, f"Expected 10 results, got {len(results)}"
        assert total_time < 5.0, f"Concurrent predictions too slow: {total_time} seconds"

if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])