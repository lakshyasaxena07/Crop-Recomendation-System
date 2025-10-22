"""
Model Comparison and Statistical Analysis
========================================

Statistical comparison of models with significance testing and detailed analysis.

Author: ML Team
Date: 2025-09-15
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold
from sklearn.metrics import accuracy_score, r2_score
import joblib
import sys
import os

# Add the parent directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

class ModelComparator:
    """Statistical comparison of machine learning models"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.comparison_results = {}
        
    def load_data(self):
        """Load preprocessed data"""
        from src.data_processing.preprocessor import CropDataPreprocessor
        
        preprocessor = CropDataPreprocessor('data/crop_data.csv')
        self.processed_data = preprocessor.run_complete_preprocessing()
        
    def statistical_comparison_classification(self, models, cv_folds=10):
        """Statistical comparison of classification models using cross-validation"""
        print(f"\n📊 Statistical comparison of classification models (CV={cv_folds})...")
        
        X = np.vstack([self.processed_data['X_train'], self.processed_data['X_val']])
        y = np.hstack([self.processed_data['y_crop_train'], self.processed_data['y_crop_val']])
        
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        
        results = {}
        cv_scores = {}
        
        for name, model in models.items():
            print(f"  Evaluating {name}...")
            scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy', n_jobs=-1)
            
            results[name] = {
                'mean_score': scores.mean(),
                'std_score': scores.std(),
                'scores': scores,
                'model': model
            }
            cv_scores[name] = scores
            
            print(f"    Mean: {scores.mean():.4f} ± {scores.std():.4f}")
        
        # Statistical significance testing
        print("\n🔬 Statistical significance testing (paired t-tests)...")
        model_names = list(results.keys())
        significance_matrix = np.zeros((len(model_names), len(model_names)))
        
        for i, model1 in enumerate(model_names):
            for j, model2 in enumerate(model_names):
                if i != j:
                    t_stat, p_value = stats.ttest_rel(cv_scores[model1], cv_scores[model2])
                    significance_matrix[i, j] = p_value
                    
                    if p_value < 0.05:
                        better_model = model1 if results[model1]['mean_score'] > results[model2]['mean_score'] else model2
                        print(f"    {model1} vs {model2}: p={p_value:.4f} (significant, {better_model} better)")
        
        return results, significance_matrix, cv_scores
    
    def statistical_comparison_regression(self, models, cv_folds=10):
        """Statistical comparison of regression models using cross-validation"""
        print(f"\n📊 Statistical comparison of regression models (CV={cv_folds})...")
        
        X = np.vstack([self.processed_data['X_train'], self.processed_data['X_val']])
        y = np.hstack([self.processed_data['y_yield_train'], self.processed_data['y_yield_val']])
        
        cv = KFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        
        results = {}
        cv_scores = {}
        
        for name, model in models.items():
            print(f"  Evaluating {name}...")
            scores = cross_val_score(model, X, y, cv=cv, scoring='r2', n_jobs=-1)
            
            results[name] = {
                'mean_score': scores.mean(),
                'std_score': scores.std(),
                'scores': scores,
                'model': model
            }
            cv_scores[name] = scores
            
            print(f"    Mean R²: {scores.mean():.4f} ± {scores.std():.4f}")
        
        # Statistical significance testing
        print("\n🔬 Statistical significance testing (paired t-tests)...")
        model_names = list(results.keys())
        significance_matrix = np.zeros((len(model_names), len(model_names)))
        
        for i, model1 in enumerate(model_names):
            for j, model2 in enumerate(model_names):
                if i != j:
                    t_stat, p_value = stats.ttest_rel(cv_scores[model1], cv_scores[model2])
                    significance_matrix[i, j] = p_value
                    
                    if p_value < 0.05:
                        better_model = model1 if results[model1]['mean_score'] > results[model2]['mean_score'] else model2
                        print(f"    {model1} vs {model2}: p={p_value:.4f} (significant, {better_model} better)")
        
        return results, significance_matrix, cv_scores
    
    def model_ranking_analysis(self, clf_results, reg_results):
        """Rank models based on multiple criteria"""
        print("\n🏆 Model ranking analysis...")
        
        # Classification ranking
        clf_ranking = []
        for name, result in clf_results.items():
            clf_ranking.append({
                'model': name,
                'mean_accuracy': result['mean_score'],
                'std_accuracy': result['std_score'],
                'stability': 1 / (result['std_score'] + 1e-6)  # Higher is better
            })
        
        clf_df = pd.DataFrame(clf_ranking)
        clf_df['rank_accuracy'] = clf_df['mean_accuracy'].rank(ascending=False)
        clf_df['rank_stability'] = clf_df['stability'].rank(ascending=False)
        clf_df['combined_rank'] = (clf_df['rank_accuracy'] + clf_df['rank_stability']) / 2
        clf_df = clf_df.sort_values('combined_rank')
        
        # Regression ranking
        reg_ranking = []
        for name, result in reg_results.items():
            reg_ranking.append({
                'model': name,
                'mean_r2': result['mean_score'],
                'std_r2': result['std_score'],
                'stability': 1 / (result['std_score'] + 1e-6)  # Higher is better
            })
        
        reg_df = pd.DataFrame(reg_ranking)
        reg_df['rank_r2'] = reg_df['mean_r2'].rank(ascending=False)
        reg_df['rank_stability'] = reg_df['stability'].rank(ascending=False)
        reg_df['combined_rank'] = (reg_df['rank_r2'] + reg_df['rank_stability']) / 2
        reg_df = reg_df.sort_values('combined_rank')
        
        print("Classification Model Rankings:")
        print(clf_df[['model', 'mean_accuracy', 'std_accuracy', 'combined_rank']].to_string(index=False))
        
        print("\nRegression Model Rankings:")
        print(reg_df[['model', 'mean_r2', 'std_r2', 'combined_rank']].to_string(index=False))
        
        return clf_df, reg_df
    
    def create_comparison_visualizations(self, clf_results, reg_results, clf_scores, reg_scores):
        """Create detailed comparison visualizations"""
        print("\n📊 Creating comparison visualizations...")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Classification accuracy box plots
        ax1 = axes[0, 0]
        clf_data = [scores for scores in clf_scores.values()]
        clf_labels = list(clf_scores.keys())
        
        bp1 = ax1.boxplot(clf_data, labels=clf_labels, patch_artist=True)
        ax1.set_title('Classification Model Performance Distribution')
        ax1.set_ylabel('Accuracy')
        ax1.tick_params(axis='x', rotation=45)
        
        # Color box plots
        colors = plt.cm.Set3(np.linspace(0, 1, len(bp1['boxes'])))
        for patch, color in zip(bp1['boxes'], colors):
            patch.set_facecolor(color)
        
        # 2. Regression R² box plots
        ax2 = axes[0, 1]
        reg_data = [scores for scores in reg_scores.values()]
        reg_labels = list(reg_scores.keys())
        
        bp2 = ax2.boxplot(reg_data, labels=reg_labels, patch_artist=True)
        ax2.set_title('Regression Model Performance Distribution')
        ax2.set_ylabel('R² Score')
        ax2.tick_params(axis='x', rotation=45)
        
        # Color box plots
        colors = plt.cm.Set3(np.linspace(0, 1, len(bp2['boxes'])))
        for patch, color in zip(bp2['boxes'], colors):
            patch.set_facecolor(color)
        
        # 3. Mean vs Std scatter plot for classification
        ax3 = axes[0, 2]
        clf_means = [result['mean_score'] for result in clf_results.values()]
        clf_stds = [result['std_score'] for result in clf_results.values()]
        
        scatter = ax3.scatter(clf_means, clf_stds, s=100, alpha=0.7, c=range(len(clf_means)), cmap='viridis')
        for i, name in enumerate(clf_results.keys()):
            ax3.annotate(name, (clf_means[i], clf_stds[i]), xytext=(5, 5), 
                        textcoords='offset points', fontsize=8)
        
        ax3.set_xlabel('Mean Accuracy')
        ax3.set_ylabel('Standard Deviation')
        ax3.set_title('Classification: Mean vs Variability')
        ax3.grid(True, alpha=0.3)
        
        # 4. Mean vs Std scatter plot for regression
        ax4 = axes[1, 0]
        reg_means = [result['mean_score'] for result in reg_results.values()]
        reg_stds = [result['std_score'] for result in reg_results.values()]
        
        scatter = ax4.scatter(reg_means, reg_stds, s=100, alpha=0.7, c=range(len(reg_means)), cmap='plasma')
        for i, name in enumerate(reg_results.keys()):
            ax4.annotate(name, (reg_means[i], reg_stds[i]), xytext=(5, 5), 
                        textcoords='offset points', fontsize=8)
        
        ax4.set_xlabel('Mean R² Score')
        ax4.set_ylabel('Standard Deviation')
        ax4.set_title('Regression: Mean vs Variability')
        ax4.grid(True, alpha=0.3)
        
        # 5. Classification performance comparison
        ax5 = axes[1, 1]
        clf_names = list(clf_results.keys())
        clf_means = [clf_results[name]['mean_score'] for name in clf_names]
        clf_errors = [clf_results[name]['std_score'] for name in clf_names]
        
        bars = ax5.bar(clf_names, clf_means, yerr=clf_errors, capsize=5, alpha=0.7, color='skyblue')
        ax5.set_title('Classification Model Comparison')
        ax5.set_ylabel('Accuracy')
        ax5.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, mean in zip(bars, clf_means):
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                    f'{mean:.3f}', ha='center', va='bottom', fontsize=8)
        
        # 6. Regression performance comparison
        ax6 = axes[1, 2]
        reg_names = list(reg_results.keys())
        reg_means = [reg_results[name]['mean_score'] for name in reg_names]
        reg_errors = [reg_results[name]['std_score'] for name in reg_names]
        
        bars = ax6.bar(reg_names, reg_means, yerr=reg_errors, capsize=5, alpha=0.7, color='lightcoral')
        ax6.set_title('Regression Model Comparison')
        ax6.set_ylabel('R² Score')
        ax6.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, mean in zip(bars, reg_means):
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                    f'{mean:.3f}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.savefig('notebooks/model_comparison_analysis.png', dpi=300, bbox_inches='tight')
        print("✅ Comparison visualizations saved to 'notebooks/model_comparison_analysis.png'")
        plt.show()
    
    def generate_comparison_report(self, clf_results, reg_results, clf_ranking, reg_ranking):
        """Generate a comprehensive comparison report"""
        print("\n📄 Generating comparison report...")
        
        report = []
        report.append("=" * 80)
        report.append("COMPREHENSIVE MODEL COMPARISON REPORT")
        report.append("=" * 80)
        report.append(f"Generated on: {pd.Timestamp.now()}")
        report.append("")
        
        # Classification Results
        report.append("CLASSIFICATION MODELS PERFORMANCE")
        report.append("-" * 50)
        report.append(f"{'Model':<20} {'Mean Acc':<12} {'Std Dev':<12} {'Rank':<8}")
        report.append("-" * 50)
        
        for _, row in clf_ranking.iterrows():
            report.append(f"{row['model']:<20} {row['mean_accuracy']:<12.4f} {row['std_accuracy']:<12.4f} {row['combined_rank']:<8.1f}")
        
        report.append("")
        
        # Regression Results
        report.append("REGRESSION MODELS PERFORMANCE")
        report.append("-" * 50)
        report.append(f"{'Model':<20} {'Mean R²':<12} {'Std Dev':<12} {'Rank':<8}")
        report.append("-" * 50)
        
        for _, row in reg_ranking.iterrows():
            report.append(f"{row['model']:<20} {row['mean_r2']:<12.4f} {row['std_r2']:<12.4f} {row['combined_rank']:<8.1f}")
        
        report.append("")
        
        # Best Models
        best_clf = clf_ranking.iloc[0]
        best_reg = reg_ranking.iloc[0]
        
        report.append("RECOMMENDED MODELS")
        report.append("-" * 30)
        report.append(f"Best Classification Model: {best_clf['model']}")
        report.append(f"  - Accuracy: {best_clf['mean_accuracy']:.4f} ± {best_clf['std_accuracy']:.4f}")
        report.append(f"  - Stability Rank: {best_clf['rank_stability']:.1f}")
        report.append("")
        report.append(f"Best Regression Model: {best_reg['model']}")
        report.append(f"  - R² Score: {best_reg['mean_r2']:.4f} ± {best_reg['std_r2']:.4f}")
        report.append(f"  - Stability Rank: {best_reg['rank_stability']:.1f}")
        
        report.append("")
        report.append("=" * 80)
        
        # Save report
        with open('notebooks/model_comparison_report.txt', 'w') as f:
            f.write('\n'.join(report))
        
        print("✅ Comparison report saved to 'notebooks/model_comparison_report.txt'")
        
        # Print summary
        print("\n" + "\n".join(report))
        
        return report

def main():
    """Main function for model comparison"""
    print("🚀 STARTING COMPREHENSIVE MODEL COMPARISON")
    print("=" * 60)
    
    comparator = ModelComparator()
    comparator.load_data()
    
    # Load saved models (assuming they exist from evaluation)
    try:
        tuning_results = joblib.load('models/tuning_results.joblib')
        print("✅ Loaded tuning results")
    except FileNotFoundError:
        print("⚠️  Tuning results not found. Run model_evaluation.py first.")
        return
    
    # For demonstration, create simple models for comparison
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression, LinearRegression
    from sklearn.naive_bayes import GaussianNB
    
    clf_models = {
        'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'logistic_regression': LogisticRegression(random_state=42, max_iter=1000),
        'naive_bayes': GaussianNB()
    }
    
    reg_models = {
        'random_forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'linear_regression': LinearRegression()
    }
    
    # Statistical comparison
    clf_results, clf_sig_matrix, clf_scores = comparator.statistical_comparison_classification(clf_models)
    reg_results, reg_sig_matrix, reg_scores = comparator.statistical_comparison_regression(reg_models)
    
    # Model ranking
    clf_ranking, reg_ranking = comparator.model_ranking_analysis(clf_results, reg_results)
    
    # Visualizations
    comparator.create_comparison_visualizations(clf_results, reg_results, clf_scores, reg_scores)
    
    # Generate report
    report = comparator.generate_comparison_report(clf_results, reg_results, clf_ranking, reg_ranking)
    
    print("\n🎉 MODEL COMPARISON COMPLETE!")
    
    return {
        'classification_results': clf_results,
        'regression_results': reg_results,
        'rankings': {'classification': clf_ranking, 'regression': reg_ranking},
        'report': report
    }

if __name__ == "__main__":
    results = main()