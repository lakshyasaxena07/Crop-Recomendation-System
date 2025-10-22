"""
Quick Model Evaluation and Hyperparameter Tuning
================================================

Efficient model evaluation with focused hyperparameter search for demonstration.

Author: ML Team  
Date: 2025-09-15
"""

import numpy as np
import pandas as pd
import joblib
import os
import sys
from sklearn.model_selection import GridSearchCV, cross_val_score, StratifiedKFold, KFold
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import (
    classification_report, accuracy_score, precision_score, recall_score, 
    f1_score, mean_squared_error, mean_absolute_error, r2_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Add the parent directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

class QuickModelEvaluator:
    """Quick and efficient model evaluation"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        
    def load_data(self):
        """Load preprocessed data"""
        print("🚀 QUICK MODEL EVALUATION & HYPERPARAMETER TUNING")
        print("=" * 60)
        print("📥 Loading preprocessed data...")
        
        from src.data_processing.preprocessor import CropDataPreprocessor
        
        preprocessor = CropDataPreprocessor('data/crop_data.csv')
        self.processed_data = preprocessor.run_complete_preprocessing()
        
        print(f"✅ Data loaded: {self.processed_data['X_train'].shape[0]} training samples")
        
    def get_optimized_models(self):
        """Get models with focused hyperparameter grids"""
        print("\n🎯 Setting up optimized models...")
        
        clf_models = {
            'random_forest': {
                'model': RandomForestClassifier(random_state=self.random_state),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [10, 20],
                    'min_samples_split': [2, 5]
                }
            },
            'logistic_regression': {
                'model': LogisticRegression(random_state=self.random_state, max_iter=1000),
                'params': {
                    'C': [1.0, 10.0],
                    'penalty': ['l2']
                }
            },
            'naive_bayes': {
                'model': GaussianNB(),
                'params': {
                    'var_smoothing': [1e-9, 1e-8]
                }
            }
        }
        
        reg_models = {
            'random_forest': {
                'model': RandomForestRegressor(random_state=self.random_state),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [10, 20],
                    'min_samples_split': [2, 5]
                }
            },
            'ridge': {
                'model': Ridge(random_state=self.random_state),
                'params': {
                    'alpha': [1.0, 10.0]
                }
            },
            'knn': {
                'model': KNeighborsRegressor(),
                'params': {
                    'n_neighbors': [5, 7],
                    'weights': ['uniform', 'distance']
                }
            }
        }
        
        return clf_models, reg_models
    
    def tune_models(self, models, X, y, cv_folds=3, is_classification=True):
        """Quick hyperparameter tuning"""
        print(f"\n🔧 Tuning {'classification' if is_classification else 'regression'} models...")
        
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state) if is_classification else \
             KFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        
        scoring = 'accuracy' if is_classification else 'r2'
        
        tuned_models = {}
        
        for name, model_info in models.items():
            print(f"  🔍 Tuning {name}...")
            
            try:
                grid_search = GridSearchCV(
                    estimator=model_info['model'],
                    param_grid=model_info['params'],
                    cv=cv,
                    scoring=scoring,
                    n_jobs=-1,
                    verbose=0
                )
                
                grid_search.fit(X, y)
                
                tuned_models[name] = {
                    'best_model': grid_search.best_estimator_,
                    'best_params': grid_search.best_params_,
                    'best_score': grid_search.best_score_
                }
                
                print(f"    ✅ Best score: {grid_search.best_score_:.4f}")
                
            except Exception as e:
                print(f"    ❌ Error: {str(e)}")
                
        return tuned_models
    
    def evaluate_models(self, tuned_models, X_val, y_val, is_classification=True):
        """Evaluate tuned models"""
        print(f"\n📊 Evaluating {'classification' if is_classification else 'regression'} models...")
        
        results = {}
        
        for name, model_info in tuned_models.items():
            if 'best_model' not in model_info:
                continue
                
            model = model_info['best_model']
            y_pred = model.predict(X_val)
            
            if is_classification:
                accuracy = accuracy_score(y_val, y_pred)
                precision = precision_score(y_val, y_pred, average='weighted')
                recall = recall_score(y_val, y_pred, average='weighted')
                f1 = f1_score(y_val, y_pred, average='weighted')
                
                results[name] = {
                    'model': model,
                    'best_params': model_info['best_params'],
                    'cv_score': model_info['best_score'],
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1
                }
                
                print(f"\n{name.upper()}:")
                print(f"  CV Score: {model_info['best_score']:.4f}")
                print(f"  Validation Accuracy: {accuracy:.4f}")
                print(f"  F1-Score: {f1:.4f}")
                
            else:
                mse = mean_squared_error(y_val, y_pred)
                rmse = np.sqrt(mse)
                mae = mean_absolute_error(y_val, y_pred)
                r2 = r2_score(y_val, y_pred)
                
                results[name] = {
                    'model': model,
                    'best_params': model_info['best_params'],
                    'cv_score': model_info['best_score'],
                    'rmse': rmse,
                    'mae': mae,
                    'r2': r2
                }
                
                print(f"\n{name.upper()}:")
                print(f"  CV R² Score: {model_info['best_score']:.4f}")
                print(f"  Validation R²: {r2:.4f}")
                print(f"  RMSE: {rmse:.4f}")
        
        return results
    
    def feature_importance_analysis(self, results):
        """Analyze feature importance for tree-based models"""
        print("\n🌳 Feature importance analysis...")
        
        for name, result in results.items():
            model = result['model']
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                top_indices = np.argsort(importances)[::-1][:10]
                
                print(f"\n{name.upper()} - Top 10 Features:")
                for i, idx in enumerate(top_indices):
                    print(f"{i+1:2d}. Feature {idx:<3} {importances[idx]:.4f}")
    
    def create_comparison_plots(self, clf_results, reg_results):
        """Create comparison visualizations"""
        print("\n📊 Creating visualizations...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Classification accuracy comparison
        ax1 = axes[0, 0]
        clf_names = list(clf_results.keys())
        clf_accuracies = [clf_results[name]['accuracy'] for name in clf_names]
        
        bars = ax1.bar(clf_names, clf_accuracies, color='skyblue', alpha=0.8)
        ax1.set_title('Classification Model Accuracy')
        ax1.set_ylabel('Accuracy')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, acc in zip(bars, clf_accuracies):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                    f'{acc:.3f}', ha='center', va='bottom')
        
        # Regression R² comparison
        ax2 = axes[0, 1]
        reg_names = list(reg_results.keys())
        reg_r2_scores = [reg_results[name]['r2'] for name in reg_names]
        
        bars = ax2.bar(reg_names, reg_r2_scores, color='lightcoral', alpha=0.8)
        ax2.set_title('Regression Model R² Score')
        ax2.set_ylabel('R² Score')
        ax2.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, r2 in zip(bars, reg_r2_scores):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                    f'{r2:.3f}', ha='center', va='bottom')
        
        # Classification metrics comparison
        ax3 = axes[1, 0]
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        x = np.arange(len(clf_names))
        width = 0.2
        
        for i, metric in enumerate(metrics):
            values = [clf_results[name][metric] for name in clf_names]
            ax3.bar(x + i*width, values, width, label=metric.capitalize(), alpha=0.8)
        
        ax3.set_title('Classification Metrics Comparison')
        ax3.set_ylabel('Score')
        ax3.set_xticks(x + width * 1.5)
        ax3.set_xticklabels(clf_names)
        ax3.legend()
        ax3.tick_params(axis='x', rotation=45)
        
        # Regression metrics comparison
        ax4 = axes[1, 1]
        reg_rmse = [reg_results[name]['rmse'] for name in reg_names]
        
        bars = ax4.bar(reg_names, reg_rmse, color='orange', alpha=0.8)
        ax4.set_title('Regression Model RMSE')
        ax4.set_ylabel('RMSE')
        ax4.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, rmse in zip(bars, reg_rmse):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + max(reg_rmse)*0.01,
                    f'{rmse:.2f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('notebooks/quick_evaluation_results.png', dpi=300, bbox_inches='tight')
        print("✅ Visualizations saved to 'notebooks/quick_evaluation_results.png'")
        plt.show()
    
    def save_best_models(self, clf_results, reg_results):
        """Save the best models"""
        print("\n💾 Saving best models...")
        
        # Find best models
        best_clf_name = max(clf_results.keys(), key=lambda x: clf_results[x]['accuracy'])
        best_reg_name = max(reg_results.keys(), key=lambda x: reg_results[x]['r2'])
        
        best_clf_model = clf_results[best_clf_name]['model']
        best_reg_model = reg_results[best_reg_name]['model']
        
        # Save models
        joblib.dump(best_clf_model, 'models/best_tuned_quick_classifier.joblib')
        joblib.dump(best_reg_model, 'models/best_tuned_quick_regressor.joblib')
        
        # Save results summary
        summary = {
            'best_classifier': {
                'name': best_clf_name,
                'accuracy': clf_results[best_clf_name]['accuracy'],
                'params': clf_results[best_clf_name]['best_params']
            },
            'best_regressor': {
                'name': best_reg_name,
                'r2_score': reg_results[best_reg_name]['r2'],
                'params': reg_results[best_reg_name]['best_params']
            }
        }
        
        joblib.dump(summary, 'models/quick_tuning_results.joblib')
        
        print(f"✅ Best classifier: {best_clf_name} (Accuracy: {clf_results[best_clf_name]['accuracy']:.4f})")
        print(f"✅ Best regressor: {best_reg_name} (R²: {reg_results[best_reg_name]['r2']:.4f})")
        
        return summary
    
    def run_evaluation(self):
        """Run complete quick evaluation"""
        print("🚀 STARTING QUICK MODEL EVALUATION")
        print("=" * 60)
        
        # Load data
        self.load_data()
        
        # Get models
        clf_models, reg_models = self.get_optimized_models()
        
        # Prepare data
        X_train = self.processed_data['X_train']
        y_crop_train = self.processed_data['y_crop_train']
        y_yield_train = self.processed_data['y_yield_train']
        X_val = self.processed_data['X_val']
        y_crop_val = self.processed_data['y_crop_val']
        y_yield_val = self.processed_data['y_yield_val']
        
        # Tune models
        tuned_clf_models = self.tune_models(clf_models, X_train, y_crop_train, is_classification=True)
        tuned_reg_models = self.tune_models(reg_models, X_train, y_yield_train, is_classification=False)
        
        # Evaluate models
        clf_results = self.evaluate_models(tuned_clf_models, X_val, y_crop_val, is_classification=True)
        reg_results = self.evaluate_models(tuned_reg_models, X_val, y_yield_val, is_classification=False)
        
        # Feature importance
        self.feature_importance_analysis({**clf_results, **reg_results})
        
        # Create visualizations
        self.create_comparison_plots(clf_results, reg_results)
        
        # Save best models
        summary = self.save_best_models(clf_results, reg_results)
        
        print("\n🎉 QUICK EVALUATION COMPLETE!")
        print("=" * 60)
        print(f"📊 Best Classifier: {summary['best_classifier']['name']} ({summary['best_classifier']['accuracy']:.4f})")
        print(f"📈 Best Regressor: {summary['best_regressor']['name']} ({summary['best_regressor']['r2_score']:.4f})")
        
        return {
            'classification_results': clf_results,
            'regression_results': reg_results,
            'summary': summary
        }

def main():
    """Main function"""
    evaluator = QuickModelEvaluator()
    results = evaluator.run_evaluation()
    return results

if __name__ == "__main__":
    results = main()