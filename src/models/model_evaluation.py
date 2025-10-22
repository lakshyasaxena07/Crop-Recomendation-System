"""
Advanced Model Evaluation and Hyperparameter Tuning
==================================================

Comprehensive model evaluation with cross-validation, hyperparameter optimization,
and detailed performance analysis for the crop recommendation system.

Author: ML Team
Date: 2025-09-15
"""

import numpy as np
import pandas as pd
import joblib
import os
import sys
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, cross_val_score, StratifiedKFold, KFold,
    validation_curve, learning_curve
)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, mean_squared_error, mean_absolute_error,
    r2_score, make_scorer
)
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Add the parent directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

class ModelEvaluator:
    """Advanced model evaluation and hyperparameter tuning"""
    
    def __init__(self, data_path='data/crop_data.csv', random_state=42):
        self.data_path = data_path
        self.random_state = random_state
        self.results = {}
        self.best_models = {}
        self.cv_scores = {}
        
    def load_data(self):
        """Load preprocessed data"""
        print("🚀 ADVANCED MODEL EVALUATION & HYPERPARAMETER TUNING")
        print("=" * 70)
        print("📥 Loading preprocessed data...")
        
        from src.data_processing.preprocessor import CropDataPreprocessor
        
        preprocessor = CropDataPreprocessor(self.data_path)
        self.processed_data = preprocessor.run_complete_preprocessing()
        
        print(f"✅ Data loaded: {self.processed_data['X_train'].shape[0]} training samples")
        print(f"✅ Features: {self.processed_data['X_train'].shape[1]}")
        print(f"✅ Crop classes: {len(self.processed_data['crop_classes'])}")
        
        return self.processed_data
    
    def get_classification_models(self):
        """Get classification models with hyperparameter grids"""
        print("\n🎯 Defining classification models and hyperparameter grids...")
        
        models = {
            'random_forest': {
                'model': RandomForestClassifier(random_state=self.random_state),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2']
                }
            },
            'logistic_regression': {
                'model': LogisticRegression(random_state=self.random_state, max_iter=1000),
                'params': {
                    'C': [0.1, 1.0, 10.0, 100.0],
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear', 'saga']
                }
            },
            'gradient_boosting': {
                'model': GradientBoostingClassifier(random_state=self.random_state),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7],
                    'subsample': [0.8, 0.9, 1.0]
                }
            },
            'knn': {
                'model': KNeighborsClassifier(),
                'params': {
                    'n_neighbors': [3, 5, 7, 9, 11],
                    'weights': ['uniform', 'distance'],
                    'metric': ['euclidean', 'manhattan']
                }
            },
            'naive_bayes': {
                'model': GaussianNB(),
                'params': {
                    'var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6]
                }
            }
        }
        
        print(f"✅ Defined {len(models)} classification models")
        return models
    
    def get_regression_models(self):
        """Get regression models with hyperparameter grids"""
        print("\n📈 Defining regression models and hyperparameter grids...")
        
        models = {
            'random_forest': {
                'model': RandomForestRegressor(random_state=self.random_state),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2']
                }
            },
            'gradient_boosting': {
                'model': GradientBoostingRegressor(random_state=self.random_state),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7],
                    'subsample': [0.8, 0.9, 1.0]
                }
            },
            'ridge': {
                'model': Ridge(random_state=self.random_state),
                'params': {
                    'alpha': [0.1, 1.0, 10.0, 100.0],
                    'solver': ['auto', 'svd', 'cholesky', 'lsqr']
                }
            },
            'lasso': {
                'model': Lasso(random_state=self.random_state),
                'params': {
                    'alpha': [0.1, 1.0, 10.0, 100.0],
                    'max_iter': [1000, 2000, 3000]
                }
            },
            'knn': {
                'model': KNeighborsRegressor(),
                'params': {
                    'n_neighbors': [3, 5, 7, 9, 11],
                    'weights': ['uniform', 'distance'],
                    'metric': ['euclidean', 'manhattan']
                }
            }
        }
        
        print(f"✅ Defined {len(models)} regression models")
        return models
    
    def hyperparameter_tuning_classification(self, models, cv_folds=5):
        """Perform hyperparameter tuning for classification models"""
        print(f"\n🔧 Hyperparameter tuning for classification (CV={cv_folds})...")
        
        X_train = self.processed_data['X_train']
        y_train = self.processed_data['y_crop_train']
        
        # Stratified cross-validation
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        
        tuned_models = {}
        
        for name, model_info in models.items():
            print(f"\n  🔍 Tuning {name}...")
            
            try:
                # Grid search with cross-validation
                grid_search = GridSearchCV(
                    estimator=model_info['model'],
                    param_grid=model_info['params'],
                    cv=cv,
                    scoring='accuracy',
                    n_jobs=-1,
                    verbose=0
                )
                
                grid_search.fit(X_train, y_train)
                
                tuned_models[name] = {
                    'best_model': grid_search.best_estimator_,
                    'best_params': grid_search.best_params_,
                    'best_score': grid_search.best_score_,
                    'cv_results': grid_search.cv_results_
                }
                
                print(f"    ✅ Best score: {grid_search.best_score_:.4f}")
                print(f"    ✅ Best params: {grid_search.best_params_}")
                
            except Exception as e:
                print(f"    ❌ Error tuning {name}: {str(e)}")
                tuned_models[name] = {'error': str(e)}
        
        return tuned_models
    
    def hyperparameter_tuning_regression(self, models, cv_folds=5):
        """Perform hyperparameter tuning for regression models"""
        print(f"\n🔧 Hyperparameter tuning for regression (CV={cv_folds})...")
        
        X_train = self.processed_data['X_train']
        y_train = self.processed_data['y_yield_train']
        
        # K-fold cross-validation
        cv = KFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        
        tuned_models = {}
        
        for name, model_info in models.items():
            print(f"\n  🔍 Tuning {name}...")
            
            try:
                # Grid search with cross-validation
                grid_search = GridSearchCV(
                    estimator=model_info['model'],
                    param_grid=model_info['params'],
                    cv=cv,
                    scoring='r2',
                    n_jobs=-1,
                    verbose=0
                )
                
                grid_search.fit(X_train, y_train)
                
                tuned_models[name] = {
                    'best_model': grid_search.best_estimator_,
                    'best_params': grid_search.best_params_,
                    'best_score': grid_search.best_score_,
                    'cv_results': grid_search.cv_results_
                }
                
                print(f"    ✅ Best R² score: {grid_search.best_score_:.4f}")
                print(f"    ✅ Best params: {grid_search.best_params_}")
                
            except Exception as e:
                print(f"    ❌ Error tuning {name}: {str(e)}")
                tuned_models[name] = {'error': str(e)}
        
        return tuned_models
    
    def comprehensive_evaluation_classification(self, tuned_models):
        """Comprehensive evaluation of classification models"""
        print("\n📊 Comprehensive classification evaluation...")
        
        X_val = self.processed_data['X_val']
        y_val = self.processed_data['y_crop_val']
        crop_classes = self.processed_data['crop_classes']
        
        results = {}
        
        for name, model_info in tuned_models.items():
            if 'error' in model_info:
                continue
                
            print(f"\n--- {name.upper()} EVALUATION ---")
            
            model = model_info['best_model']
            y_pred = model.predict(X_val)
            y_pred_proba = model.predict_proba(X_val) if hasattr(model, 'predict_proba') else None
            
            # Metrics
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
                'f1_score': f1,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"CV Score: {model_info['best_score']:.4f}")
            print(f"Validation Accuracy: {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall: {recall:.4f}")
            print(f"F1-Score: {f1:.4f}")
            
            # Classification report
            print("\\nClassification Report:")
            print(classification_report(y_val, y_pred, target_names=crop_classes))
        
        return results
    
    def comprehensive_evaluation_regression(self, tuned_models):
        """Comprehensive evaluation of regression models"""
        print("\n📊 Comprehensive regression evaluation...")
        
        X_val = self.processed_data['X_val']
        y_val = self.processed_data['y_yield_val']
        
        results = {}
        
        for name, model_info in tuned_models.items():
            if 'error' in model_info:
                continue
                
            print(f"\n--- {name.upper()} EVALUATION ---")
            
            model = model_info['best_model']
            y_pred = model.predict(X_val)
            
            # Metrics
            mse = mean_squared_error(y_val, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_val, y_pred)
            r2 = r2_score(y_val, y_pred)
            
            # Additional metrics
            mape = np.mean(np.abs((y_val - y_pred) / y_val)) * 100  # Mean Absolute Percentage Error
            
            results[name] = {
                'model': model,
                'best_params': model_info['best_params'],
                'cv_score': model_info['best_score'],
                'mse': mse,
                'rmse': rmse,
                'mae': mae,
                'r2': r2,
                'mape': mape,
                'predictions': y_pred
            }
            
            print(f"CV R² Score: {model_info['best_score']:.4f}")
            print(f"Validation R²: {r2:.4f}")
            print(f"RMSE: {rmse:.4f}")
            print(f"MAE: {mae:.4f}")
            print(f"MAPE: {mape:.2f}%")
        
        return results
    
    def learning_curves_analysis(self, best_clf_model, best_reg_model):
        """Analyze learning curves for best models"""
        print("\n📈 Learning curves analysis...")
        
        X_train = self.processed_data['X_train']
        y_crop_train = self.processed_data['y_crop_train']
        y_yield_train = self.processed_data['y_yield_train']
        
        # Learning curves for classification
        train_sizes, train_scores_clf, val_scores_clf = learning_curve(
            best_clf_model, X_train, y_crop_train,
            train_sizes=np.linspace(0.1, 1.0, 10),
            cv=5, scoring='accuracy', n_jobs=-1
        )
        
        # Learning curves for regression
        train_sizes, train_scores_reg, val_scores_reg = learning_curve(
            best_reg_model, X_train, y_yield_train,
            train_sizes=np.linspace(0.1, 1.0, 10),
            cv=5, scoring='r2', n_jobs=-1
        )
        
        return {
            'classification': {
                'train_sizes': train_sizes,
                'train_scores': train_scores_clf,
                'val_scores': val_scores_clf
            },
            'regression': {
                'train_sizes': train_sizes,
                'train_scores': train_scores_reg,
                'val_scores': val_scores_reg
            }
        }
    
    def feature_importance_analysis(self, models, feature_names):
        """Analyze feature importance for tree-based models"""
        print("\n🌳 Feature importance analysis...")
        
        importance_data = {}
        
        for name, model_info in models.items():
            if 'error' in model_info:
                continue
                
            # Handle both original and tuned model structures
            if 'best_model' in model_info:
                model = model_info['best_model']  # Tuned models
            elif 'model' in model_info:
                model = model_info['model']  # Original models
            else:
                continue  # Skip if neither structure is found
            
            if hasattr(model, 'feature_importances_'):
                importance_data[name] = {
                    'features': feature_names,
                    'importances': model.feature_importances_
                }
                
                # Top 20 features
                indices = np.argsort(model.feature_importances_)[::-1][:20]
                print(f"\n{name.upper()} - Top 20 Important Features:")
                for i, idx in enumerate(indices):
                    print(f"{i+1:2d}. {feature_names[idx]:<30} {model.feature_importances_[idx]:.4f}")
        
        return importance_data
    
    def save_best_models(self, clf_results, reg_results, save_dir='models'):
        """Save the best performing models"""
        print(f"\n💾 Saving best models to {save_dir}/...")
        
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        # Find best classification model
        best_clf_name = max(clf_results.keys(), 
                           key=lambda x: clf_results[x]['accuracy'] if 'accuracy' in clf_results[x] else 0)
        best_clf_model = clf_results[best_clf_name]['model']
        
        # Find best regression model
        best_reg_name = max(reg_results.keys(), 
                           key=lambda x: reg_results[x]['r2'] if 'r2' in reg_results[x] else 0)
        best_reg_model = reg_results[best_reg_name]['model']
        
        # Save models
        joblib.dump(best_clf_model, f'{save_dir}/best_tuned_classifier.joblib')
        joblib.dump(best_reg_model, f'{save_dir}/best_tuned_regressor.joblib')
        
        # Save results
        results_summary = {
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
        
        joblib.dump(results_summary, f'{save_dir}/tuning_results.joblib')
        
        print(f"✅ Best classifier ({best_clf_name}): {clf_results[best_clf_name]['accuracy']:.4f} accuracy")
        print(f"✅ Best regressor ({best_reg_name}): {reg_results[best_reg_name]['r2']:.4f} R²")
        
        return best_clf_model, best_reg_model, results_summary
    
    def create_visualizations(self, clf_results, reg_results, learning_curves, importance_data):
        """Create comprehensive visualizations"""
        print("\n📊 Creating visualizations...")
        
        plt.figure(figsize=(20, 24))
        
        # 1. Classification Model Comparison
        plt.subplot(4, 3, 1)
        clf_names = [name for name in clf_results.keys() if 'accuracy' in clf_results[name]]
        clf_accuracies = [clf_results[name]['accuracy'] for name in clf_names]
        
        bars = plt.bar(clf_names, clf_accuracies, color='skyblue', alpha=0.8)
        plt.title('Classification Model Accuracy Comparison')
        plt.ylabel('Accuracy')
        plt.xticks(rotation=45)
        plt.ylim(0, 1)
        
        # Add value labels on bars
        for bar, acc in zip(bars, clf_accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{acc:.3f}', ha='center', va='bottom')
        
        # 2. Regression Model Comparison
        plt.subplot(4, 3, 2)
        reg_names = [name for name in reg_results.keys() if 'r2' in reg_results[name]]
        reg_r2_scores = [reg_results[name]['r2'] for name in reg_names]
        
        bars = plt.bar(reg_names, reg_r2_scores, color='lightcoral', alpha=0.8)
        plt.title('Regression Model R² Score Comparison')
        plt.ylabel('R² Score')
        plt.xticks(rotation=45)
        plt.ylim(0, 1)
        
        # Add value labels on bars
        for bar, r2 in zip(bars, reg_r2_scores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{r2:.3f}', ha='center', va='bottom')
        
        # 3. Learning Curves - Classification
        plt.subplot(4, 3, 3)
        lc_clf = learning_curves['classification']
        train_mean = np.mean(lc_clf['train_scores'], axis=1)
        train_std = np.std(lc_clf['train_scores'], axis=1)
        val_mean = np.mean(lc_clf['val_scores'], axis=1)
        val_std = np.std(lc_clf['val_scores'], axis=1)
        
        plt.plot(lc_clf['train_sizes'], train_mean, 'o-', color='blue', label='Training')
        plt.fill_between(lc_clf['train_sizes'], train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
        plt.plot(lc_clf['train_sizes'], val_mean, 'o-', color='red', label='Validation')
        plt.fill_between(lc_clf['train_sizes'], val_mean - val_std, val_mean + val_std, alpha=0.1, color='red')
        
        plt.title('Learning Curves - Classification')
        plt.xlabel('Training Set Size')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 4. Learning Curves - Regression
        plt.subplot(4, 3, 4)
        lc_reg = learning_curves['regression']
        train_mean = np.mean(lc_reg['train_scores'], axis=1)
        train_std = np.std(lc_reg['train_scores'], axis=1)
        val_mean = np.mean(lc_reg['val_scores'], axis=1)
        val_std = np.std(lc_reg['val_scores'], axis=1)
        
        plt.plot(lc_reg['train_sizes'], train_mean, 'o-', color='blue', label='Training')
        plt.fill_between(lc_reg['train_sizes'], train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
        plt.plot(lc_reg['train_sizes'], val_mean, 'o-', color='red', label='Validation')
        plt.fill_between(lc_reg['train_sizes'], val_mean - val_std, val_mean + val_std, alpha=0.1, color='red')
        
        plt.title('Learning Curves - Regression')
        plt.xlabel('Training Set Size')
        plt.ylabel('R² Score')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 5. Feature Importance (first model with importance)
        if importance_data:
            plt.subplot(4, 3, 5)
            first_model = list(importance_data.keys())[0]
            importances = importance_data[first_model]['importances']
            features = importance_data[first_model]['features']
            
            # Top 15 features
            indices = np.argsort(importances)[::-1][:15]
            
            plt.barh(range(len(indices)), importances[indices], color='green', alpha=0.7)
            plt.yticks(range(len(indices)), [features[i] for i in indices])
            plt.title(f'Top 15 Feature Importances - {first_model}')
            plt.xlabel('Importance')
            plt.gca().invert_yaxis()
        
        # 6. RMSE Comparison for Regression
        plt.subplot(4, 3, 6)
        reg_rmse = [reg_results[name]['rmse'] for name in reg_names]
        
        bars = plt.bar(reg_names, reg_rmse, color='orange', alpha=0.8)
        plt.title('Regression Model RMSE Comparison')
        plt.ylabel('RMSE')
        plt.xticks(rotation=45)
        
        # Add value labels on bars
        for bar, rmse in zip(bars, reg_rmse):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(reg_rmse)*0.01, 
                    f'{rmse:.2f}', ha='center', va='bottom')
        
        # 7-12. Additional detailed plots can be added here
        
        plt.tight_layout()
        plt.savefig('notebooks/model_evaluation_results.png', dpi=300, bbox_inches='tight')
        print("✅ Visualizations saved to 'notebooks/model_evaluation_results.png'")
        
        plt.show()
    
    def run_complete_evaluation(self):
        """Run complete model evaluation pipeline"""
        print("🚀 STARTING COMPLETE MODEL EVALUATION PIPELINE")
        print("=" * 70)
        
        # Load data
        self.load_data()
        
        # Get models
        clf_models = self.get_classification_models()
        reg_models = self.get_regression_models()
        
        # Hyperparameter tuning
        tuned_clf_models = self.hyperparameter_tuning_classification(clf_models)
        tuned_reg_models = self.hyperparameter_tuning_regression(reg_models)
        
        # Comprehensive evaluation
        clf_results = self.comprehensive_evaluation_classification(tuned_clf_models)
        reg_results = self.comprehensive_evaluation_regression(tuned_reg_models)
        
        # Save best models
        best_clf, best_reg, summary = self.save_best_models(clf_results, reg_results)
        
        # Learning curves analysis
        learning_curves = self.learning_curves_analysis(best_clf, best_reg)
        
        # Feature importance analysis
        feature_names = list(range(self.processed_data['X_train'].shape[1]))  # Simplified
        importance_data = self.feature_importance_analysis(
            {**tuned_clf_models, **tuned_reg_models}, 
            feature_names
        )
        
        # Create visualizations
        self.create_visualizations(clf_results, reg_results, learning_curves, importance_data)
        
        print("\n🎉 MODEL EVALUATION COMPLETE!")
        print("=" * 70)
        print(f"📊 Best Classifier: {summary['best_classifier']['name']} ({summary['best_classifier']['accuracy']:.4f})")
        print(f"📈 Best Regressor: {summary['best_regressor']['name']} ({summary['best_regressor']['r2_score']:.4f})")
        
        return {
            'classification_results': clf_results,
            'regression_results': reg_results,
            'best_models': summary,
            'learning_curves': learning_curves,
            'feature_importance': importance_data
        }

def main():
    """Main function to run model evaluation"""
    evaluator = ModelEvaluator()
    results = evaluator.run_complete_evaluation()
    return results

if __name__ == "__main__":
    results = main()