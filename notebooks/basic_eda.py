#!/usr/bin/env python3
"""
Crop Recommendation System - Basic EDA
======================================

Simple exploratory data analysis without complex dependencies.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

def basic_eda():
    """Run basic exploratory data analysis"""
    print("🌾 CROP RECOMMENDATION SYSTEM - BASIC EDA")
    print("=" * 60)
    
    # Load data
    df = pd.read_csv('data/crop_data.csv')
    print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Basic info
    print("\n📋 DATASET OVERVIEW")
    print("=" * 40)
    print(f"Columns: {list(df.columns)}")
    print(f"\nData types:")
    print(df.dtypes)
    
    # Missing values
    print(f"\n❓ Missing values:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("✅ No missing values!")
    else:
        print(missing[missing > 0])
    
    # Target analysis
    print(f"\n🎯 TARGET ANALYSIS")
    print("=" * 40)
    print(f"Unique crops: {df['recommended_crop'].nunique()}")
    print(f"Crop distribution:")
    print(df['recommended_crop'].value_counts())
    
    print(f"\nYield statistics:")
    print(df['expected_yield_t_ha'].describe())
    
    # Geographical distribution
    print(f"\n🗺️ GEOGRAPHICAL ANALYSIS")
    print("=" * 40)
    print(f"States covered: {df['state'].nunique()}")
    print(f"Top 10 states by records:")
    print(df['state'].value_counts().head(10))
    
    # Environmental factors
    print(f"\n🌡️ ENVIRONMENTAL FACTORS")
    print("=" * 40)
    env_cols = ['soil_ph', 'nitrogen_kg_ha', 'phosphorus_kg_ha', 'potassium_kg_ha', 
               'annual_rainfall_mm', 'avg_temp_c', 'avg_humidity_pct']
    print(df[env_cols].describe())
    
    # Create basic visualizations
    plt.style.use('default')
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Crop distribution
    df['recommended_crop'].value_counts().head(8).plot(kind='bar', ax=axes[0,0])
    axes[0,0].set_title('Top 8 Recommended Crops')
    axes[0,0].tick_params(axis='x', rotation=45)
    
    # Yield distribution
    df['expected_yield_t_ha'].hist(bins=30, ax=axes[0,1])
    axes[0,1].set_title('Yield Distribution')
    
    # Temperature vs Humidity
    axes[0,2].scatter(df['avg_temp_c'], df['avg_humidity_pct'], alpha=0.6)
    axes[0,2].set_title('Temperature vs Humidity')
    axes[0,2].set_xlabel('Temperature (°C)')
    axes[0,2].set_ylabel('Humidity (%)')
    
    # Rainfall distribution
    df['annual_rainfall_mm'].hist(bins=30, ax=axes[1,0])
    axes[1,0].set_title('Rainfall Distribution')
    
    # Soil pH distribution
    df['soil_ph'].hist(bins=30, ax=axes[1,1])
    axes[1,1].set_title('Soil pH Distribution')
    
    # NPK nutrients
    nutrients = ['nitrogen_kg_ha', 'phosphorus_kg_ha', 'potassium_kg_ha']
    df[nutrients].boxplot(ax=axes[1,2])
    axes[1,2].set_title('NPK Nutrients')
    axes[1,2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('basic_eda_plots.png', dpi=300, bbox_inches='tight')
    print(f"\n📊 Basic plots saved as 'basic_eda_plots.png'")
    plt.show()
    
    # Key insights
    print(f"\n💡 KEY INSIGHTS")
    print("=" * 40)
    top_crop = df['recommended_crop'].value_counts().index[0]
    top_crop_count = df['recommended_crop'].value_counts().iloc[0]
    print(f"• Most recommended crop: {top_crop} ({top_crop_count} records)")
    
    high_yield_crop = df.groupby('recommended_crop')['expected_yield_t_ha'].mean().idxmax()
    high_yield_value = df.groupby('recommended_crop')['expected_yield_t_ha'].mean().max()
    print(f"• Highest average yield: {high_yield_crop} ({high_yield_value:.2f} t/ha)")
    
    print(f"• Temperature range: {df['avg_temp_c'].min():.1f}°C to {df['avg_temp_c'].max():.1f}°C")
    print(f"• Rainfall range: {df['annual_rainfall_mm'].min():.0f}mm to {df['annual_rainfall_mm'].max():.0f}mm")
    print(f"• Most common soil: {df['soil_type'].value_counts().index[0]}")
    print(f"• Most common irrigation: {df['irrigation_type'].value_counts().index[0]}")
    
    return df

if __name__ == "__main__":
    df = basic_eda()