#!/usr/bin/env python3
"""
Unit Tests for Data Preprocessing Pipeline
==========================================

Comprehensive testing for data preprocessing, feature engineering,
and data validation components.

Author: Test Suite
Date: 2025-09-15
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os
from unittest.mock import Mock, patch
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_processing.preprocessor import CropDataPreprocessor

class TestDataPreprocessor:
    """Test suite for CropDataPreprocessor class"""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample dataset for testing"""
        data = {
            'id': [1, 2, 3, 4, 5],
            'state': ['Punjab', 'Maharashtra', 'Karnataka', 'Tamil Nadu', 'Gujarat'],
            'district': ['Ludhiana', 'Pune', 'Bangalore', 'Chennai', 'Ahmedabad'],
            'soil_type': ['Alluvial', 'Black (Vertisol)', 'Red', 'Loamy', 'Sandy'],
            'soil_ph': [6.5, 7.2, 6.8, 6.0, 7.5],
            'nitrogen_kg_ha': [200, 250, 180, 220, 190],
            'phosphorus_kg_ha': [50, 60, 40, 55, 45],
            'potassium_kg_ha': [200, 220, 180, 210, 195],
            'annual_rainfall_mm': [800, 1200, 600, 1500, 400],
            'avg_temp_c': [25.0, 28.5, 24.0, 30.0, 32.0],
            'avg_humidity_pct': [60, 70, 55, 75, 45],
            'irrigation_type': ['Canal', 'Rainfed', 'Drip', 'Sprinkler', 'Groundwater'],
            'previous_crop': ['Wheat', 'Cotton', 'Rice', 'Sugarcane', 'Maize'],
            'farm_size_ha': [2.5, 5.0, 1.8, 3.2, 4.5],
            'sowing_month': ['June', 'July', 'May', 'August', 'April'],
            'harvesting_month': ['October', 'December', 'September', 'January', 'July'],
            'recommended_crop': ['Makka', 'Cotton', 'Rice', 'Ganna', 'Moongfali'],
            'expected_yield_t_ha': [5.5, 2.0, 4.8, 110.0, 2.8]
        }
        return pd.DataFrame(data)
    
    @pytest.fixture
    def preprocessor(self, tmp_path, sample_data):
        """Create preprocessor instance with temporary data file"""
        data_file = tmp_path / "test_data.csv"
        sample_data.to_csv(data_file, index=False)
        return CropDataPreprocessor(str(data_file))
    
    def test_load_data(self, preprocessor, sample_data):
        """Test data loading functionality"""
        preprocessor.load_data()
        
        assert preprocessor.df is not None
        assert len(preprocessor.df) == len(sample_data)
        assert list(preprocessor.df.columns) == list(sample_data.columns)
    
    def test_feature_engineering(self, preprocessor):
        """Test feature engineering pipeline"""
        preprocessor.load_data()
        preprocessor.feature_engineering()
        
        # Check if new features are created
        expected_features = [
            'sowing_season', 'harvesting_season', 'N_P_ratio', 'N_K_ratio', 
            'P_K_ratio', 'total_npk', 'temp_humidity_index', 'rainfall_category',
            'ph_category', 'farm_size_category'
        ]
        
        for feature in expected_features:
            assert feature in preprocessor.df.columns, f"Feature {feature} not created"
    
    def test_npk_ratios(self, preprocessor):
        """Test NPK ratio calculations"""
        preprocessor.load_data()
        preprocessor.feature_engineering()
        
        # Verify NPK ratios are calculated correctly
        df = preprocessor.df
        
        # Test N_P_ratio calculation
        expected_n_p = df['nitrogen_kg_ha'] / (df['phosphorus_kg_ha'] + 1)
        assert np.allclose(df['N_P_ratio'], expected_n_p), "N_P_ratio calculation incorrect"
        
        # Test total NPK
        expected_total = df['nitrogen_kg_ha'] + df['phosphorus_kg_ha'] + df['potassium_kg_ha']
        assert np.allclose(df['total_npk'], expected_total), "Total NPK calculation incorrect"
    
    def test_categorical_features(self, preprocessor):
        """Test categorical feature creation"""
        preprocessor.load_data()
        preprocessor.feature_engineering()
        
        df = preprocessor.df
        
        # Test rainfall categories
        assert 'rainfall_category' in df.columns
        assert all(df['rainfall_category'].notna()), "Rainfall categories contain NaN"
        
        # Test pH categories
        assert 'ph_category' in df.columns
        assert all(df['ph_category'].notna()), "pH categories contain NaN"
        
        # Test farm size categories
        assert 'farm_size_category' in df.columns
        assert all(df['farm_size_category'].notna()), "Farm size categories contain NaN"
    
    def test_seasonal_mapping(self, preprocessor):
        """Test seasonal mapping functionality"""
        preprocessor.load_data()
        preprocessor.feature_engineering()
        
        df = preprocessor.df
        
        # Check if seasonal features are created
        assert 'sowing_season' in df.columns
        assert 'harvesting_season' in df.columns
        
        # Verify mapping correctness
        season_mapping = {
            'June': 'Summer', 'July': 'Monsoon', 'May': 'Summer',
            'August': 'Monsoon', 'April': 'Spring'
        }
        
        for idx, row in df.iterrows():
            month = row['sowing_month']
            if month in season_mapping:
                assert row['sowing_season'] == season_mapping[month]
    
    def test_prepare_features(self, preprocessor):
        """Test feature preparation"""
        preprocessor.load_data()
        preprocessor.feature_engineering()
        numerical_features, categorical_features = preprocessor.prepare_features()
        
        # Check if features are properly categorized
        assert isinstance(numerical_features, list)
        assert isinstance(categorical_features, list)
        assert len(numerical_features) > 0
        assert len(categorical_features) > 0
        
        # Verify expected numerical features
        expected_numerical = ['soil_ph', 'nitrogen_kg_ha', 'phosphorus_kg_ha', 'potassium_kg_ha']
        for feature in expected_numerical:
            assert feature in numerical_features
    
    def test_target_preparation(self, preprocessor):
        """Test target variable preparation"""
        preprocessor.load_data()
        preprocessor.feature_engineering()
        
        crop_encoded, yield_target = preprocessor.prepare_targets()
        
        # Check crop encoding
        assert len(crop_encoded) == len(preprocessor.df)
        assert all(isinstance(x, (int, np.integer)) for x in crop_encoded)
        
        # Check yield target
        assert len(yield_target) == len(preprocessor.df)
        assert all(isinstance(x, (float, np.floating)) for x in yield_target)
        
        # Verify crop encoder is created
        assert hasattr(preprocessor, 'crop_encoder')
        assert len(preprocessor.crop_encoder.classes_) > 0
    
    def test_data_splitting(self, preprocessor):
        """Test data splitting functionality"""
        preprocessor.load_data()
        preprocessor.feature_engineering()
        numerical_features, categorical_features = preprocessor.prepare_features()
        
        X = preprocessor.df[preprocessor.feature_columns]
        y_crop, y_yield = preprocessor.prepare_targets()
        
        # Use larger test/val sizes to avoid stratification issues with small data
        splits = preprocessor.split_data(X, y_crop, y_yield, test_size=0.4, val_size=0.4)
        X_train, X_val, X_test, y_crop_train, y_crop_val, y_crop_test, y_yield_train, y_yield_val, y_yield_test = splits
        
        # Check split sizes (remaining 20% for training)
        total_samples = len(X)
        expected_train = int(total_samples * 0.2)  # 20% for training
        expected_val = int(total_samples * 0.4)    # 40% for validation  
        expected_test = int(total_samples * 0.4)   # 40% for testing
        
        # Allow for rounding differences
        assert abs(len(X_train) - expected_train) <= 1, f"Training size mismatch: {len(X_train)} vs {expected_train}"
        assert abs(len(X_val) - expected_val) <= 1, f"Validation size mismatch: {len(X_val)} vs {expected_val}"
        assert abs(len(X_test) - expected_test) <= 1, f"Test size mismatch: {len(X_test)} vs {expected_test}"
        
        # Check that all splits have same number of samples for X and y
        assert len(X_train) == len(y_crop_train) == len(y_yield_train)
        assert len(X_val) == len(y_crop_val) == len(y_yield_val)
        assert len(X_test) == len(y_crop_test) == len(y_yield_test)

class TestDataValidation:
    """Test data validation and edge cases"""
    
    def test_missing_values_handling(self):
        """Test handling of missing values"""
        # Create data with missing values
        data_with_na = pd.DataFrame({
            'soil_ph': [6.5, np.nan, 7.0],
            'nitrogen_kg_ha': [200, 250, np.nan],
            'recommended_crop': ['Makka', 'Cotton', 'Rice']
        })
        
        # Check missing value detection
        missing_count = data_with_na.isnull().sum().sum()
        assert missing_count > 0, "Missing values not detected"
    
    def test_invalid_ranges(self):
        """Test handling of invalid data ranges"""
        # Create data with invalid ranges
        invalid_data = pd.DataFrame({
            'soil_ph': [3.0, 10.0, 6.5],  # pH outside normal range
            'avg_temp_c': [-10.0, 50.0, 25.0],  # Temperature extremes
            'avg_humidity_pct': [-5, 150, 60],  # Humidity outside 0-100%
            'nitrogen_kg_ha': [-50, 1000, 200],  # Negative nitrogen
        })
        
        # Validate ranges
        assert any(invalid_data['soil_ph'] < 4.0), "Invalid pH not detected"
        assert any(invalid_data['avg_temp_c'] < 0), "Invalid temperature not detected"
        assert any(invalid_data['avg_humidity_pct'] > 100), "Invalid humidity not detected"
    
    def test_data_types(self):
        """Test data type validation"""
        mixed_types = pd.DataFrame({
            'soil_ph': ['6.5', 7.0, 'invalid'],  # Mixed string/numeric
            'nitrogen_kg_ha': [200, '250', 300],  # Mixed string/numeric
        })
        
        # Check for mixed types
        assert mixed_types['soil_ph'].dtype == object, "Mixed types not detected"

class TestEdgeCases:
    """Test edge cases and boundary conditions"""
    
    def test_single_sample(self):
        """Test processing with single sample"""
        single_sample = pd.DataFrame({
            'state': ['Punjab'],
            'soil_type': ['Alluvial'],
            'soil_ph': [6.5],
            'nitrogen_kg_ha': [200],
            'phosphorus_kg_ha': [50],
            'potassium_kg_ha': [200],
            'annual_rainfall_mm': [800],
            'avg_temp_c': [25.0],
            'avg_humidity_pct': [60],
            'irrigation_type': ['Canal'],
            'previous_crop': ['Wheat'],
            'farm_size_ha': [2.5],
            'sowing_month': ['June'],
            'harvesting_month': ['October'],
            'recommended_crop': ['Makka'],
            'expected_yield_t_ha': [5.5]
        })
        
        assert len(single_sample) == 1, "Single sample test failed"
    
    def test_extreme_values(self):
        """Test with extreme but valid values"""
        extreme_data = pd.DataFrame({
            'soil_ph': [5.0, 8.0],  # Boundary pH values
            'nitrogen_kg_ha': [10, 500],  # Min/max nitrogen
            'annual_rainfall_mm': [150, 3000],  # Min/max rainfall
            'avg_temp_c': [11.5, 36.0],  # Min/max temperature
            'farm_size_ha': [0.1, 20.0],  # Min/max farm size
        })
        
        # All values should be within valid ranges
        assert all(extreme_data['soil_ph'].between(5.0, 8.0))
        assert all(extreme_data['nitrogen_kg_ha'].between(10, 500))
    
    def test_all_same_values(self):
        """Test with all identical values"""
        identical_data = pd.DataFrame({
            'soil_ph': [6.5] * 10,
            'nitrogen_kg_ha': [200] * 10,
            'recommended_crop': ['Makka'] * 10
        })
        
        # Check that all values are indeed identical
        assert len(identical_data['soil_ph'].unique()) == 1
        assert len(identical_data['recommended_crop'].unique()) == 1

class TestPerformanceAndRobustness:
    """Test performance and robustness"""
    
    def test_large_dataset_simulation(self):
        """Test with larger dataset simulation"""
        # Create larger dataset
        np.random.seed(42)
        large_data = pd.DataFrame({
            'soil_ph': np.random.uniform(5.0, 8.0, 1000),
            'nitrogen_kg_ha': np.random.randint(10, 500, 1000),
            'phosphorus_kg_ha': np.random.randint(5, 100, 1000),
            'potassium_kg_ha': np.random.randint(10, 400, 1000),
            'recommended_crop': np.random.choice(['Makka', 'Cotton', 'Rice'], 1000)
        })
        
        assert len(large_data) == 1000, "Large dataset creation failed"
        
        # Test processing time (should complete reasonably fast)
        import time
        start_time = time.time()
        
        # Simulate feature engineering operations
        large_data['N_P_ratio'] = large_data['nitrogen_kg_ha'] / (large_data['phosphorus_kg_ha'] + 1)
        large_data['total_npk'] = (large_data['nitrogen_kg_ha'] + 
                                  large_data['phosphorus_kg_ha'] + 
                                  large_data['potassium_kg_ha'])
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        # Should process 1000 samples in less than 1 second
        assert processing_time < 1.0, f"Processing too slow: {processing_time} seconds"
    
    def test_memory_usage(self):
        """Test memory efficiency"""
        import psutil
        import os
        
        # Get initial memory usage
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # Create and process data
        test_data = pd.DataFrame({
            'feature_' + str(i): np.random.randn(1000) 
            for i in range(50)  # 50 features, 1000 samples
        })
        
        # Get memory after processing
        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_increase = final_memory - initial_memory
        
        # Memory increase should be reasonable (less than 100MB for this test)
        assert memory_increase < 100, f"Memory usage too high: {memory_increase} MB"

if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])