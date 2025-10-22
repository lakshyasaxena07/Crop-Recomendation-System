#!/usr/bin/env python3
"""
Crop Recommendation Data Preprocessor
=====================================

Comprehensive data preprocessing pipeline for crop recommendation system.
Handles feature engineering, encoding, and data transformation.

Author: Your Name
Date: 2025-09-15
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import os

class CropDataPreprocessor:
    """Comprehensive data preprocessor for crop recommendation dataset"""
    
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.feature_columns = None
        self.target_columns = ['recommended_crop', 'expected_yield_t_ha']
        self.preprocessor = None
        self.label_encoders = {}
        self.scaler = StandardScaler()
        
    def load_data(self):
        """Load and validate dataset"""
        print("Loading dataset...")
        self.df = pd.read_csv(self.data_path)
        print(f"✅ Dataset loaded: {self.df.shape}")
        
        # Validate no missing values
        if self.df.isnull().sum().sum() > 0:
            print("⚠️ Warning: Missing values detected")
        else:
            print("✅ No missing values detected")
            
        return self.df
    
    def feature_engineering(self):
        """Create new features from existing data"""
        print("\n🔧 Feature Engineering...")
        
        # Create seasonal features
        season_mapping = {
            'January': 'Winter', 'February': 'Winter', 'March': 'Spring',
            'April': 'Spring', 'May': 'Summer', 'June': 'Summer',
            'July': 'Monsoon', 'August': 'Monsoon', 'September': 'Monsoon',
            'October': 'Post-Monsoon', 'November': 'Winter', 'December': 'Winter',
            'Continuous': 'Continuous'
        }
        
        self.df['sowing_season'] = self.df['sowing_month'].map(season_mapping)
        self.df['harvesting_season'] = self.df['harvesting_month'].map(season_mapping)
        
        # NPK ratio features
        self.df['N_P_ratio'] = self.df['nitrogen_kg_ha'] / (self.df['phosphorus_kg_ha'] + 1)
        self.df['N_K_ratio'] = self.df['nitrogen_kg_ha'] / (self.df['potassium_kg_ha'] + 1)
        self.df['P_K_ratio'] = self.df['phosphorus_kg_ha'] / (self.df['potassium_kg_ha'] + 1)
        
        # Total NPK
        self.df['total_npk'] = (self.df['nitrogen_kg_ha'] + 
                               self.df['phosphorus_kg_ha'] + 
                               self.df['potassium_kg_ha'])
        
        # Climate comfort index
        self.df['temp_humidity_index'] = self.df['avg_temp_c'] * self.df['avg_humidity_pct'] / 100
        
        # Rainfall categories
        self.df['rainfall_category'] = pd.cut(self.df['annual_rainfall_mm'], 
                                            bins=[0, 500, 1000, 1500, 5000],
                                            labels=['Low', 'Medium', 'High', 'Very_High'])
        
        # Soil pH categories
        self.df['ph_category'] = pd.cut(self.df['soil_ph'], 
                                      bins=[0, 6.0, 7.0, 8.0, 10.0],
                                      labels=['Acidic', 'Slightly_Acidic', 'Neutral', 'Alkaline'])
        
        # Farm size categories
        self.df['farm_size_category'] = pd.cut(self.df['farm_size_ha'], 
                                             bins=[0, 2, 5, 10, 100],
                                             labels=['Small', 'Medium', 'Large', 'Very_Large'])
        
        print(f"✅ Created {7} new engineered features")
        
    def prepare_features(self):
        """Prepare feature columns for modeling"""
        print("\n📊 Preparing features...")
        
        # Define feature groups
        numerical_features = [
            'soil_ph', 'nitrogen_kg_ha', 'phosphorus_kg_ha', 'potassium_kg_ha',
            'annual_rainfall_mm', 'avg_temp_c', 'avg_humidity_pct', 'farm_size_ha',
            'N_P_ratio', 'N_K_ratio', 'P_K_ratio', 'total_npk', 'temp_humidity_index'
        ]
        
        categorical_features = [
            'state', 'district', 'soil_type', 'irrigation_type', 'previous_crop',
            'sowing_month', 'harvesting_month', 'sowing_season', 'harvesting_season',
            'rainfall_category', 'ph_category', 'farm_size_category'
        ]
        
        self.feature_columns = numerical_features + categorical_features
        
        print(f"✅ Selected {len(numerical_features)} numerical and {len(categorical_features)} categorical features")
        
        return numerical_features, categorical_features
    
    def create_preprocessor(self, numerical_features, categorical_features):
        """Create preprocessing pipeline"""
        print("\n⚙️ Creating preprocessing pipeline...")
        
        # Preprocessing for numerical data
        numerical_transformer = StandardScaler()
        
        # Preprocessing for categorical data
        categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        
        # Bundle preprocessing
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        print("✅ Preprocessing pipeline created")
        
    def prepare_targets(self):
        """Prepare target variables"""
        print("\n🎯 Preparing target variables...")
        
        # Encode crop labels
        self.crop_encoder = LabelEncoder()
        crop_encoded = self.crop_encoder.fit_transform(self.df['recommended_crop'])
        
        # Yield target (continuous)
        yield_target = self.df['expected_yield_t_ha'].values
        
        print(f"✅ Crop classes: {len(self.crop_encoder.classes_)}")
        print(f"✅ Crop mapping: {dict(zip(self.crop_encoder.classes_, range(len(self.crop_encoder.classes_))))}")
        
        return crop_encoded, yield_target
    
    def split_data(self, X, y_crop, y_yield, test_size=0.2, val_size=0.1, random_state=42):
        """Split data into train, validation, and test sets"""
        print(f"\n📊 Splitting data (train: {1-test_size-val_size:.1f}, val: {val_size:.1f}, test: {test_size:.1f})...")
        
        # First split: separate test set
        X_temp, X_test, y_crop_temp, y_crop_test, y_yield_temp, y_yield_test = train_test_split(
            X, y_crop, y_yield, test_size=test_size, random_state=random_state, stratify=y_crop
        )
        
        # Second split: separate train and validation
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_crop_train, y_crop_val, y_yield_train, y_yield_val = train_test_split(
            X_temp, y_crop_temp, y_yield_temp, test_size=val_size_adjusted, 
            random_state=random_state, stratify=y_crop_temp
        )
        
        print(f"✅ Train set: {X_train.shape[0]} samples")
        print(f"✅ Validation set: {X_val.shape[0]} samples")
        print(f"✅ Test set: {X_test.shape[0]} samples")
        
        return (X_train, X_val, X_test, 
                y_crop_train, y_crop_val, y_crop_test,
                y_yield_train, y_yield_val, y_yield_test)
    
    def fit_transform_data(self, X_train, X_val, X_test):
        """Fit preprocessor and transform data"""
        print("\n🔄 Fitting and transforming data...")
        
        # Fit on training data
        X_train_processed = self.preprocessor.fit_transform(X_train)
        
        # Transform validation and test data
        X_val_processed = self.preprocessor.transform(X_val)
        X_test_processed = self.preprocessor.transform(X_test)
        
        print(f"✅ Processed feature dimensions: {X_train_processed.shape[1]}")
        
        return X_train_processed, X_val_processed, X_test_processed
    
    def save_preprocessor(self, save_dir='models'):
        """Save preprocessor and encoders"""
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
            
        print(f"\n💾 Saving preprocessor to {save_dir}/...")
        
        # Save preprocessor
        joblib.dump(self.preprocessor, f'{save_dir}/preprocessor.joblib')
        
        # Save crop encoder
        joblib.dump(self.crop_encoder, f'{save_dir}/crop_encoder.joblib')
        
        # Save feature names
        feature_names = {
            'numerical_features': self.feature_columns[:13],  # First 13 are numerical
            'categorical_features': self.feature_columns[13:],  # Rest are categorical
            'all_features': self.feature_columns
        }
        joblib.dump(feature_names, f'{save_dir}/feature_names.joblib')
        
        print("✅ Preprocessor saved successfully")
    
    def get_feature_names(self):
        """Get processed feature names"""
        if self.preprocessor is None:
            return None
            
        # Get feature names from transformers
        num_features = self.feature_columns[:13]  # Numerical features
        cat_features = self.preprocessor.named_transformers_['cat'].get_feature_names_out(
            self.feature_columns[13:]  # Categorical features
        )
        
        all_features = list(num_features) + list(cat_features)
        return all_features
    
    def run_complete_preprocessing(self):
        """Run complete preprocessing pipeline"""
        print("🚀 STARTING COMPLETE PREPROCESSING PIPELINE")
        print("=" * 60)
        
        # Load data
        self.load_data()
        
        # Feature engineering
        self.feature_engineering()
        
        # Prepare features
        numerical_features, categorical_features = self.prepare_features()
        
        # Create preprocessor
        self.create_preprocessor(numerical_features, categorical_features)
        
        # Prepare features and targets
        X = self.df[self.feature_columns]
        y_crop, y_yield = self.prepare_targets()
        
        # Split data
        splits = self.split_data(X, y_crop, y_yield)
        X_train, X_val, X_test, y_crop_train, y_crop_val, y_crop_test, y_yield_train, y_yield_val, y_yield_test = splits
        
        # Fit and transform
        X_train_processed, X_val_processed, X_test_processed = self.fit_transform_data(X_train, X_val, X_test)
        
        # Save preprocessor
        self.save_preprocessor()
        
        print("\n🎉 PREPROCESSING COMPLETE!")
        print("=" * 60)
        
        # Return processed data
        return {
            'X_train': X_train_processed, 'X_val': X_val_processed, 'X_test': X_test_processed,
            'y_crop_train': y_crop_train, 'y_crop_val': y_crop_val, 'y_crop_test': y_crop_test,
            'y_yield_train': y_yield_train, 'y_yield_val': y_yield_val, 'y_yield_test': y_yield_test,
            'feature_names': self.get_feature_names(),
            'crop_classes': self.crop_encoder.classes_
        }

def main():
    """Main function to run preprocessing"""
    preprocessor = CropDataPreprocessor('data/crop_data.csv')
    processed_data = preprocessor.run_complete_preprocessing()
    
    # Display summary
    print(f"\n📊 PREPROCESSING SUMMARY:")
    print(f"Training samples: {processed_data['X_train'].shape[0]}")
    print(f"Features: {processed_data['X_train'].shape[1]}")
    print(f"Crop classes: {len(processed_data['crop_classes'])}")
    print(f"Crops: {', '.join(processed_data['crop_classes'])}")
    
    return processed_data

if __name__ == "__main__":
    processed_data = main()