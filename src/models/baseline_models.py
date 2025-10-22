#!/usr/bin/env python3
"""
Baseline Models for Crop Recommendation System
==============================================

Implements simple baseline models for crop recommendation and yield prediction.
Provides foundation for model comparison and establishes performance benchmarks.

Author: Your Name
Date: 2025-09-15
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score,
                           mean_squared_error, mean_absolute_error, r2_score)
from sklearn.dummy import DummyClassifier, DummyRegressor
import joblib
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns

# Add the parent directory to the path to import preprocessor
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

class BaselineModels:
    """Baseline models for crop recommendation and yield prediction"""
    
    def __init__(self, data_path='data/crop_data.csv'):
        self.data_path = data_path
        self.models = {}
        self.results = {}
        
    def load_preprocessed_data(self):
        """Load preprocessed data"""
        print("📥 Loading preprocessed data...")
        
        # Import and run preprocessor
        from src.data_processing.preprocessor import CropDataPreprocessor
        
        preprocessor = CropDataPreprocessor(self.data_path)
        processed_data = preprocessor.run_complete_preprocessing()
        
        return processed_data
    
    def create_baseline_classifiers(self):
        """Create baseline classification models"""
        print("\n🎯 Creating baseline classification models...")
        
        classifiers = {
            'dummy_most_frequent': DummyClassifier(strategy='most_frequent'),
            'dummy_uniform': DummyClassifier(strategy='uniform'),
            'logistic_regression': LogisticRegression(random_state=42, max_iter=1000),
            'naive_bayes': GaussianNB(),
            'knn': KNeighborsClassifier(n_neighbors=5),
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42)
        }
        
        print(f"✅ Created {len(classifiers)} classification models")
        return classifiers
    
    def create_baseline_regressors(self):
        """Create baseline regression models"""
        print("\n📈 Creating baseline regression models...")
        
        regressors = {
            'dummy_mean': DummyRegressor(strategy='mean'),
            'dummy_median': DummyRegressor(strategy='median'),
            'linear_regression': LinearRegression(),
            'knn_regressor': KNeighborsRegressor(n_neighbors=5),
            'random_forest_regressor': RandomForestRegressor(n_estimators=100, random_state=42)
        }
        
        print(f"✅ Created {len(regressors)} regression models")
        return regressors
    
    def train_classifiers(self, classifiers, X_train, y_crop_train):
        """Train classification models"""
        print("\n🏋️ Training classification models...")
        
        trained_classifiers = {}
        
        for name, model in classifiers.items():
            print(f"  Training {name}...")
            try:
                model.fit(X_train, y_crop_train)
                trained_classifiers[name] = model
                print(f"  ✅ {name} trained successfully")
            except Exception as e:
                print(f"  ❌ Error training {name}: {str(e)}")
        
        return trained_classifiers
    
    def train_regressors(self, regressors, X_train, y_yield_train):
        """Train regression models"""
        print("\n🏋️ Training regression models...")
        
        trained_regressors = {}
        
        for name, model in regressors.items():
            print(f"  Training {name}...")
            try:
                model.fit(X_train, y_yield_train)
                trained_regressors[name] = model
                print(f"  ✅ {name} trained successfully")
            except Exception as e:
                print(f"  ❌ Error training {name}: {str(e)}")
        
        return trained_regressors
    
    def evaluate_classifiers(self, classifiers, X_val, y_crop_val, crop_classes):
        """Evaluate classification models"""
        print("\n📊 Evaluating classification models...")
        
        results = {}
        
        for name, model in classifiers.items():
            print(f"\n--- {name.upper()} ---")
            
            try:
                # Predictions
                y_pred = model.predict(X_val)
                
                # Metrics
                accuracy = accuracy_score(y_crop_val, y_pred)
                
                results[name] = {
                    'accuracy': accuracy,
                    'predictions': y_pred,
                    'model': model
                }
                
                print(f"Accuracy: {accuracy:.4f}")
                print(f"Classification Report:")
                print(classification_report(y_crop_val, y_pred, target_names=crop_classes))
                
            except Exception as e:
                print(f"❌ Error evaluating {name}: {str(e)}")
                results[name] = {'error': str(e)}
        
        return results
    
    def evaluate_regressors(self, regressors, X_val, y_yield_val):
        """Evaluate regression models"""
        print("\n📊 Evaluating regression models...")
        
        results = {}
        
        for name, model in regressors.items():
            print(f"\n--- {name.upper()} ---")
            
            try:
                # Predictions
                y_pred = model.predict(X_val)
                
                # Metrics
                mse = mean_squared_error(y_yield_val, y_pred)
                rmse = np.sqrt(mse)
                mae = mean_absolute_error(y_yield_val, y_pred)
                r2 = r2_score(y_yield_val, y_pred)
                
                results[name] = {
                    'mse': mse,
                    'rmse': rmse,
                    'mae': mae,
                    'r2': r2,
                    'predictions': y_pred,
                    'model': model
                }
                
                print(f"RMSE: {rmse:.4f}")
                print(f"MAE: {mae:.4f}")
                print(f"R²: {r2:.4f}")
                
            except Exception as e:
                print(f"❌ Error evaluating {name}: {str(e)}")
                results[name] = {'error': str(e)}
        
        return results
    
    def create_visualizations(self, clf_results, reg_results, crop_classes):
        """Create visualizations for model comparison"""
        print("\n📈 Creating visualizations...")
        
        # Classification results
        plt.figure(figsize=(15, 10))
        
        # Subplot 1: Classification Accuracy
        plt.subplot(2, 3, 1)
        clf_names = [name for name, result in clf_results.items() if 'accuracy' in result]
        clf_accuracies = [result['accuracy'] for name, result in clf_results.items() if 'accuracy' in result]
        
        plt.bar(clf_names, clf_accuracies, color='skyblue', alpha=0.8)
        plt.title('Classification Model Accuracy')
        plt.ylabel('Accuracy')
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        
        # Subplot 2: Regression RMSE
        plt.subplot(2, 3, 2)
        reg_names = [name for name, result in reg_results.items() if 'rmse' in result]
        reg_rmses = [result['rmse'] for name, result in reg_results.items() if 'rmse' in result]
        
        plt.bar(reg_names, reg_rmses, color='lightcoral', alpha=0.8)
        plt.title('Regression Model RMSE')
        plt.ylabel('RMSE')
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        
        # Subplot 3: Regression R²
        plt.subplot(2, 3, 3)
        reg_r2s = [result['r2'] for name, result in reg_results.items() if 'r2' in result]
        
        plt.bar(reg_names, reg_r2s, color='lightgreen', alpha=0.8)
        plt.title('Regression Model R²')
        plt.ylabel('R² Score')
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        
        # Subplot 4: Best Classification Confusion Matrix
        plt.subplot(2, 3, 4)
        if clf_names:
            best_clf_name = max(clf_names, key=lambda x: clf_results[x]['accuracy'])
            best_clf_result = clf_results[best_clf_name]
            
            # Get validation data for confusion matrix
            # This is a simplified version - ideally we'd pass actual validation data
            plt.text(0.5, 0.5, f'Best Classifier:\n{best_clf_name}\nAccuracy: {best_clf_result["accuracy"]:.4f}', 
                    ha='center', va='center', transform=plt.gca().transAxes, fontsize=12)
            plt.title('Best Classification Model')
            plt.axis('off')
        
        # Subplot 5: Regression Performance Comparison
        plt.subplot(2, 3, 5)
        if reg_names:
            x_pos = np.arange(len(reg_names))
            plt.bar(x_pos - 0.2, reg_rmses, 0.4, label='RMSE', color='lightcoral', alpha=0.8)
            plt.bar(x_pos + 0.2, [r * 10 for r in reg_r2s], 0.4, label='R² × 10', color='lightgreen', alpha=0.8)
            plt.xlabel('Models')
            plt.ylabel('Score')
            plt.title('Regression Model Comparison')
            plt.xticks(x_pos, reg_names, rotation=45)
            plt.legend()
            plt.grid(axis='y', alpha=0.3)
        
        # Subplot 6: Model Summary
        plt.subplot(2, 3, 6)
        summary_text = "BASELINE MODEL SUMMARY\n\n"
        if clf_names:
            best_clf = max(clf_names, key=lambda x: clf_results[x]['accuracy'])
            summary_text += f"Best Classifier: {best_clf}\n"
            summary_text += f"Best Accuracy: {clf_results[best_clf]['accuracy']:.4f}\n\n"
        
        if reg_names:
            best_reg = min(reg_names, key=lambda x: reg_results[x]['rmse'])
            summary_text += f"Best Regressor: {best_reg}\n"
            summary_text += f"Best RMSE: {reg_results[best_reg]['rmse']:.4f}\n"
            summary_text += f"Best R²: {reg_results[best_reg]['r2']:.4f}"
        
        plt.text(0.1, 0.9, summary_text, transform=plt.gca().transAxes, 
                fontsize=10, verticalalignment='top', fontfamily='monospace')
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig('notebooks/baseline_model_results.png', dpi=300, bbox_inches='tight')
        print("✅ Visualizations saved to 'notebooks/baseline_model_results.png'")
        plt.show()
    
    def save_best_models(self, clf_results, reg_results, save_dir='models'):
        """Save best performing models"""
        print(f"\n💾 Saving best models to {save_dir}/...")
        
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        # Save best classifier
        if clf_results:
            clf_names = [name for name, result in clf_results.items() if 'accuracy' in result]
            if clf_names:
                best_clf_name = max(clf_names, key=lambda x: clf_results[x]['accuracy'])
                best_clf_model = clf_results[best_clf_name]['model']
                joblib.dump(best_clf_model, f'{save_dir}/best_baseline_classifier.joblib')
                print(f"✅ Best classifier ({best_clf_name}) saved")
        
        # Save best regressor
        if reg_results:
            reg_names = [name for name, result in reg_results.items() if 'rmse' in result]
            if reg_names:
                best_reg_name = min(reg_names, key=lambda x: reg_results[x]['rmse'])
                best_reg_model = reg_results[best_reg_name]['model']
                joblib.dump(best_reg_model, f'{save_dir}/best_baseline_regressor.joblib')
                print(f"✅ Best regressor ({best_reg_name}) saved")
    
    def run_baseline_experiments(self):
        """Run complete baseline model experiments"""
        print("🚀 STARTING BASELINE MODEL EXPERIMENTS")
        print("=" * 60)
        
        # Load data
        processed_data = self.load_preprocessed_data()
        
        # Extract data
        X_train = processed_data['X_train']
        X_val = processed_data['X_val']
        y_crop_train = processed_data['y_crop_train']
        y_crop_val = processed_data['y_crop_val']
        y_yield_train = processed_data['y_yield_train']
        y_yield_val = processed_data['y_yield_val']
        crop_classes = processed_data['crop_classes']
        
        # Create models
        classifiers = self.create_baseline_classifiers()
        regressors = self.create_baseline_regressors()
        
        # Train models
        trained_classifiers = self.train_classifiers(classifiers, X_train, y_crop_train)
        trained_regressors = self.train_regressors(regressors, X_train, y_yield_train)
        
        # Evaluate models
        clf_results = self.evaluate_classifiers(trained_classifiers, X_val, y_crop_val, crop_classes)
        reg_results = self.evaluate_regressors(trained_regressors, X_val, y_yield_val)
        
        # Create visualizations
        self.create_visualizations(clf_results, reg_results, crop_classes)
        
        # Save best models
        self.save_best_models(clf_results, reg_results)
        
        print("\n🎉 BASELINE EXPERIMENTS COMPLETE!")
        print("=" * 60)
        
        return {
            'classification_results': clf_results,
            'regression_results': reg_results,
            'processed_data': processed_data
        }

def main():
    """Main function to run baseline experiments"""
    baseline = BaselineModels()
    results = baseline.run_baseline_experiments()
    
    return results

if __name__ == "__main__":
    results = main()