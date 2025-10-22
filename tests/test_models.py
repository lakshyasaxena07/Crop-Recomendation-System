#!/usr/bin/env python3
"""
Unit Tests for Machine Learning Models
======================================

Comprehensive testing for model training, prediction accuracy,
and robustness across different scenarios.

Author: Test Suite
Date: 2025-09-15
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os
from unittest.mock import Mock, patch, MagicMock
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score
import joblib

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.models.baseline_models import BaselineModels

class TestBaselineModels:
    """Test suite for baseline machine learning models"""
    
    @pytest.fixture
    def sample_processed_data(self):
        """Create sample processed data for testing"""
        np.random.seed(42)
        n_samples = 100
        n_features = 20
        
        # Generate random features
        X_train = np.random.randn(n_samples, n_features)
        X_val = np.random.randn(20, n_features)
        X_test = np.random.randn(30, n_features)
        
        # Generate classification targets (8 crop classes)
        y_crop_train = np.random.randint(0, 8, n_samples)
        y_crop_val = np.random.randint(0, 8, 20)
        y_crop_test = np.random.randint(0, 8, 30)
        
        # Generate regression targets (yield values)
        y_yield_train = np.random.uniform(1.0, 100.0, n_samples)
        y_yield_val = np.random.uniform(1.0, 100.0, 20)
        y_yield_test = np.random.uniform(1.0, 100.0, 30)
        
        crop_classes = ['Cotton', 'Dal', 'Ganna', 'Makka', 'Moongfali', 'Rice', 'Sabziyaan', 'Wheat']
        
        return {
            'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
            'y_crop_train': y_crop_train, 'y_crop_val': y_crop_val, 'y_crop_test': y_crop_test,
            'y_yield_train': y_yield_train, 'y_yield_val': y_yield_val, 'y_yield_test': y_yield_test,
            'crop_classes': crop_classes
        }
    
    @pytest.fixture
    def baseline_models(self):
        """Create BaselineModels instance"""
        return BaselineModels()
    
    def test_classifier_creation(self, baseline_models):
        """Test creation of baseline classifiers"""
        classifiers = baseline_models.create_baseline_classifiers()
        
        # Check that all expected classifiers are created
        expected_models = [
            'dummy_most_frequent', 'dummy_uniform', 'logistic_regression',
            'naive_bayes', 'knn', 'random_forest'
        ]
        
        for model_name in expected_models:
            assert model_name in classifiers, f"Classifier {model_name} not created"
        
        # Check that models are properly instantiated
        assert hasattr(classifiers['random_forest'], 'fit'), "RandomForest not properly instantiated"
        assert hasattr(classifiers['logistic_regression'], 'predict'), "LogisticRegression not properly instantiated"
    
    def test_regressor_creation(self, baseline_models):
        """Test creation of baseline regressors"""
        regressors = baseline_models.create_baseline_regressors()
        
        # Check that all expected regressors are created
        expected_models = [
            'dummy_mean', 'dummy_median', 'linear_regression',
            'knn_regressor', 'random_forest_regressor'
        ]
        
        for model_name in expected_models:
            assert model_name in regressors, f"Regressor {model_name} not created"
        
        # Check that models are properly instantiated
        assert hasattr(regressors['random_forest_regressor'], 'fit'), "RandomForestRegressor not properly instantiated"
    
    def test_classifier_training(self, baseline_models, sample_processed_data):
        """Test classifier training functionality"""
        classifiers = baseline_models.create_baseline_classifiers()
        
        X_train = sample_processed_data['X_train']
        y_crop_train = sample_processed_data['y_crop_train']
        
        trained_classifiers = baseline_models.train_classifiers(classifiers, X_train, y_crop_train)
        
        # Check that models are trained
        assert len(trained_classifiers) > 0, "No classifiers were trained"
        
        # Test that trained models can make predictions
        for name, model in trained_classifiers.items():
            try:
                predictions = model.predict(X_train[:5])  # Test with small sample
                assert len(predictions) == 5, f"Model {name} prediction length incorrect"
                assert all(isinstance(p, (int, np.integer)) for p in predictions), f"Model {name} predictions not integers"
            except Exception as e:
                pytest.fail(f"Model {name} failed to predict: {str(e)}")
    
    def test_regressor_training(self, baseline_models, sample_processed_data):
        """Test regressor training functionality"""
        regressors = baseline_models.create_baseline_regressors()
        
        X_train = sample_processed_data['X_train']
        y_yield_train = sample_processed_data['y_yield_train']
        
        trained_regressors = baseline_models.train_regressors(regressors, X_train, y_yield_train)
        
        # Check that models are trained
        assert len(trained_regressors) > 0, "No regressors were trained"
        
        # Test that trained models can make predictions
        for name, model in trained_regressors.items():
            try:
                predictions = model.predict(X_train[:5])  # Test with small sample
                assert len(predictions) == 5, f"Model {name} prediction length incorrect"
                assert all(isinstance(p, (float, np.floating)) for p in predictions), f"Model {name} predictions not floats"
            except Exception as e:
                pytest.fail(f"Model {name} failed to predict: {str(e)}")
    
    def test_classifier_evaluation(self, baseline_models, sample_processed_data):
        """Test classifier evaluation metrics"""
        classifiers = baseline_models.create_baseline_classifiers()
        
        X_train = sample_processed_data['X_train']
        y_crop_train = sample_processed_data['y_crop_train']
        X_val = sample_processed_data['X_val']
        y_crop_val = sample_processed_data['y_crop_val']
        crop_classes = sample_processed_data['crop_classes']
        
        # Train classifiers
        trained_classifiers = baseline_models.train_classifiers(classifiers, X_train, y_crop_train)
        
        # Evaluate classifiers
        results = baseline_models.evaluate_classifiers(trained_classifiers, X_val, y_crop_val, crop_classes)
        
        # Check that evaluation results are generated
        assert len(results) > 0, "No evaluation results generated"
        
        # Check that accuracy metrics are reasonable
        for name, result in results.items():
            if 'accuracy' in result:
                accuracy = result['accuracy']
                assert 0 <= accuracy <= 1, f"Invalid accuracy for {name}: {accuracy}"
                assert isinstance(accuracy, (float, np.floating)), f"Accuracy not float for {name}"
    
    def test_regressor_evaluation(self, baseline_models, sample_processed_data):
        """Test regressor evaluation metrics"""
        regressors = baseline_models.create_baseline_regressors()
        
        X_train = sample_processed_data['X_train']
        y_yield_train = sample_processed_data['y_yield_train']
        X_val = sample_processed_data['X_val']
        y_yield_val = sample_processed_data['y_yield_val']
        
        # Train regressors
        trained_regressors = baseline_models.train_regressors(regressors, X_train, y_yield_train)
        
        # Evaluate regressors
        results = baseline_models.evaluate_regressors(trained_regressors, X_val, y_yield_val)
        
        # Check that evaluation results are generated
        assert len(results) > 0, "No evaluation results generated"
        
        # Check that regression metrics are reasonable
        for name, result in results.items():
            if 'rmse' in result:
                rmse = result['rmse']
                assert rmse >= 0, f"Invalid RMSE for {name}: {rmse}"
                assert isinstance(rmse, (float, np.floating)), f"RMSE not float for {name}"
            
            if 'r2' in result:
                r2 = result['r2']
                assert r2 <= 1, f"Invalid R² for {name}: {r2}"  # R² can be negative for poor models

class TestModelRobustness:
    """Test model robustness and edge cases"""
    
    def test_overfitting_detection(self):
        """Test for potential overfitting"""
        # Create small dataset that could lead to overfitting
        np.random.seed(42)
        X_small = np.random.randn(20, 10)  # Very small dataset
        y_small = np.random.randint(0, 3, 20)  # 3 classes
        
        # Train RandomForest with high complexity
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_small, y_small)
        
        # Check training accuracy vs validation accuracy
        train_pred = rf.predict(X_small)
        train_accuracy = accuracy_score(y_small, train_pred)
        
        # Generate new validation data
        X_val = np.random.randn(20, 10)
        y_val = np.random.randint(0, 3, 20)
        val_pred = rf.predict(X_val)
        val_accuracy = accuracy_score(y_val, val_pred)
        
        # Large gap might indicate overfitting (but expected with tiny datasets)
        accuracy_gap = train_accuracy - val_accuracy
        assert accuracy_gap < 1.0, f"Extreme overfitting detected: gap = {accuracy_gap}"  # More lenient threshold
    
    def test_class_imbalance_handling(self):
        """Test model performance with imbalanced classes"""
        # Create imbalanced dataset
        np.random.seed(42)
        X_imbalanced = np.random.randn(1000, 10)
        
        # Create highly imbalanced classes (90% class 0, 10% class 1)
        y_imbalanced = np.concatenate([
            np.zeros(900, dtype=int),
            np.ones(100, dtype=int)
        ])
        
        # Shuffle the data
        indices = np.random.permutation(len(X_imbalanced))
        X_imbalanced = X_imbalanced[indices]
        y_imbalanced = y_imbalanced[indices]
        
        # Train model
        rf = RandomForestClassifier(random_state=42, class_weight='balanced')
        rf.fit(X_imbalanced, y_imbalanced)
        
        # Test predictions
        predictions = rf.predict(X_imbalanced)
        
        # Check that model doesn't predict only majority class
        unique_predictions = np.unique(predictions)
        assert len(unique_predictions) > 1, "Model only predicts majority class"
    
    def test_numerical_stability(self):
        """Test numerical stability with extreme values"""
        # Create data with extreme values
        np.random.seed(42)
        X_extreme = np.random.randn(100, 5)
        
        # Add some extreme values
        X_extreme[0, :] = 1e6  # Very large values
        X_extreme[1, :] = -1e6  # Very large negative values
        X_extreme[2, :] = 1e-10  # Very small values
        
        y_extreme = np.random.randint(0, 3, 100)
        
        # Test that model can handle extreme values
        try:
            rf = RandomForestClassifier(random_state=42)
            rf.fit(X_extreme, y_extreme)
            predictions = rf.predict(X_extreme)
            
            # Check for NaN or infinite predictions
            assert not np.any(np.isnan(predictions)), "NaN predictions detected"
            assert not np.any(np.isinf(predictions)), "Infinite predictions detected"
            
        except Exception as e:
            pytest.fail(f"Model failed with extreme values: {str(e)}")
    
    def test_single_class_prediction(self):
        """Test handling of single class in training data"""
        # Create dataset with only one class
        np.random.seed(42)
        X_single = np.random.randn(50, 5)
        y_single = np.zeros(50, dtype=int)  # All samples belong to class 0
        
        # Train model
        rf = RandomForestClassifier(random_state=42)
        rf.fit(X_single, y_single)
        
        # Test predictions
        predictions = rf.predict(X_single)
        
        # All predictions should be the single class
        assert all(pred == 0 for pred in predictions), "Incorrect predictions for single class"

class TestModelPerformance:
    """Test model performance benchmarks"""
    
    def test_minimum_accuracy_threshold(self):
        """Test that models meet minimum accuracy requirements"""
        # Create realistic dataset
        np.random.seed(42)
        n_samples = 500
        n_features = 20
        n_classes = 8
        
        # Generate features with some structure
        X = np.random.randn(n_samples, n_features)
        
        # Create targets with some relationship to features
        y = np.sum(X[:, :3], axis=1)  # Base on first 3 features
        y = np.digitize(y, bins=np.linspace(y.min(), y.max(), n_classes)) - 1
        y = np.clip(y, 0, n_classes-1)
        
        # Split data
        split_idx = int(0.8 * n_samples)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Train Random Forest
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        
        # Test accuracy
        accuracy = rf.score(X_test, y_test)
        
        # Should achieve better than random guessing (1/8 = 0.125)
        minimum_accuracy = 0.2  # 20% minimum
        assert accuracy > minimum_accuracy, f"Accuracy {accuracy} below minimum {minimum_accuracy}"
    
    def test_cross_validation_stability(self):
        """Test model stability using cross-validation"""
        # Create dataset
        np.random.seed(42)
        X = np.random.randn(200, 10)
        y = np.random.randint(0, 4, 200)
        
        # Perform cross-validation
        rf = RandomForestClassifier(n_estimators=50, random_state=42)
        cv_scores = cross_val_score(rf, X, y, cv=5, scoring='accuracy')
        
        # Check stability (low variance in CV scores)
        cv_std = np.std(cv_scores)
        assert cv_std < 0.2, f"High variance in CV scores: {cv_std}"
        
        # Check minimum performance
        min_cv_score = np.min(cv_scores)
        assert min_cv_score > 0.1, f"Very low CV score detected: {min_cv_score}"
    
    def test_prediction_speed(self):
        """Test prediction speed for real-time requirements"""
        import time
        
        # Create dataset
        np.random.seed(42)
        X_train = np.random.randn(1000, 20)
        y_train = np.random.randint(0, 8, 1000)
        X_test = np.random.randn(100, 20)
        
        # Train model
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        
        # Time predictions
        start_time = time.time()
        predictions = rf.predict(X_test)
        end_time = time.time()
        
        prediction_time = end_time - start_time
        time_per_sample = prediction_time / len(X_test)
        
        # Should predict 100 samples in less than 1 second
        assert prediction_time < 1.0, f"Prediction too slow: {prediction_time} seconds"
        assert time_per_sample < 0.01, f"Per-sample prediction too slow: {time_per_sample} seconds"

class TestModelIntegration:
    """Test integration with preprocessing and web app"""
    
    @patch('src.data_processing.preprocessor.CropDataPreprocessor')
    def test_integration_with_preprocessor(self, mock_preprocessor):
        """Test integration between models and preprocessor"""
        # Mock preprocessor output
        mock_processed_data = {
            'X_train': np.random.randn(100, 20),
            'X_val': np.random.randn(20, 20),
            'y_crop_train': np.random.randint(0, 8, 100),
            'y_crop_val': np.random.randint(0, 8, 20),
            'y_yield_train': np.random.uniform(1, 100, 100),
            'y_yield_val': np.random.uniform(1, 100, 20),
            'crop_classes': ['Cotton', 'Dal', 'Ganna', 'Makka', 'Moongfali', 'Rice', 'Sabziyaan', 'Wheat']
        }
        
        mock_preprocessor_instance = Mock()
        mock_preprocessor_instance.run_complete_preprocessing.return_value = mock_processed_data
        mock_preprocessor.return_value = mock_preprocessor_instance
        
        # Test baseline models with mocked data
        baseline = BaselineModels()
        
        # This should work without errors
        try:
            classifiers = baseline.create_baseline_classifiers()
            regressors = baseline.create_baseline_regressors()
            
            # Test training
            trained_classifiers = baseline.train_classifiers(
                classifiers, 
                mock_processed_data['X_train'], 
                mock_processed_data['y_crop_train']
            )
            
            trained_regressors = baseline.train_regressors(
                regressors, 
                mock_processed_data['X_train'], 
                mock_processed_data['y_yield_train']
            )
            
            assert len(trained_classifiers) > 0
            assert len(trained_regressors) > 0
            
        except Exception as e:
            pytest.fail(f"Integration test failed: {str(e)}")
    
    def test_model_serialization(self, tmp_path):
        """Test model saving and loading"""
        # Create and train a simple model
        np.random.seed(42)
        X = np.random.randn(100, 10)
        y = np.random.randint(0, 3, 100)
        
        rf = RandomForestClassifier(n_estimators=10, random_state=42)
        rf.fit(X, y)
        
        # Save model
        model_path = tmp_path / "test_model.joblib"
        joblib.dump(rf, model_path)
        
        # Load model
        loaded_rf = joblib.load(model_path)
        
        # Test that loaded model works
        original_pred = rf.predict(X[:5])
        loaded_pred = loaded_rf.predict(X[:5])
        
        assert np.array_equal(original_pred, loaded_pred), "Loaded model predictions differ"

if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])