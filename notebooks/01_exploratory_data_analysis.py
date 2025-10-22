#!/usr/bin/env python3
"""
Crop Recommendation System - Exploratory Data Analysis
======================================================

This script performs comprehensive exploratory data analysis on the crop recommendation dataset.
Designed for India-specific agricultural data analysis.

Author: Your Name
Date: 2025-09-15
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Set style for matplotlib
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class CropDataEDA:
    """Comprehensive EDA class for crop recommendation dataset"""
    
    def __init__(self, data_path):
        """Initialize with dataset path"""
        self.data_path = data_path
        self.df = None
        self.load_data()
    
    def load_data(self):
        """Load and initial data inspection"""
        print("🌾 CROP RECOMMENDATION SYSTEM - EDA ANALYSIS")
        print("=" * 60)
        
        self.df = pd.read_csv(self.data_path)
        print(f"✅ Dataset loaded successfully!")
        print(f"📊 Shape: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
        print(f"💾 Memory usage: {self.df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
    def basic_info(self):
        """Display basic dataset information"""
        print("\n" + "="*60)
        print("📋 BASIC DATASET INFORMATION")
        print("="*60)
        
        print("\n🔍 Column Information:")
        print(self.df.info())
        
        print("\n📈 Statistical Summary:")
        print(self.df.describe())
        
        print("\n🎯 Target Variables Analysis:")
        print(f"Unique crops: {self.df['recommended_crop'].nunique()}")
        print(f"Crops: {sorted(self.df['recommended_crop'].unique())}")
        
        print(f"\nYield statistics:")
        print(f"Min yield: {self.df['expected_yield_t_ha'].min():.2f} t/ha")
        print(f"Max yield: {self.df['expected_yield_t_ha'].max():.2f} t/ha")
        print(f"Mean yield: {self.df['expected_yield_t_ha'].mean():.2f} t/ha")
    
    def missing_values_analysis(self):
        """Analyze missing values"""
        print("\n" + "="*60)
        print("❓ MISSING VALUES ANALYSIS")
        print("="*60)
        
        missing = self.df.isnull().sum()
        missing_percent = (missing / len(self.df)) * 100
        
        missing_df = pd.DataFrame({
            'Missing_Count': missing,
            'Missing_Percentage': missing_percent
        }).sort_values('Missing_Count', ascending=False)
        
        print(missing_df[missing_df['Missing_Count'] > 0])
        
        if missing_df['Missing_Count'].sum() == 0:
            print("✅ No missing values found in the dataset!")
        
    def geographical_analysis(self):
        """Analyze geographical distribution"""
        print("\n" + "="*60)
        print("🗺️ GEOGRAPHICAL DISTRIBUTION ANALYSIS")
        print("="*60)
        
        # State-wise distribution
        state_counts = self.df['state'].value_counts()
        print(f"\n📍 Records per state (Top 10):")
        print(state_counts.head(10))
        
        # District analysis
        district_counts = self.df.groupby('state')['district'].nunique()
        print(f"\n🏘️ Districts per state (Top 10):")
        print(district_counts.sort_values(ascending=False).head(10))
        
        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # State distribution
        state_counts.head(15).plot(kind='bar', ax=axes[0,0], color='skyblue')
        axes[0,0].set_title('Top 15 States by Record Count')
        axes[0,0].set_xlabel('State')
        axes[0,0].set_ylabel('Number of Records')
        axes[0,0].tick_params(axis='x', rotation=45)
        
        # Crop distribution by region (simplified)
        crop_counts = self.df['recommended_crop'].value_counts()
        crop_counts.head(10).plot(kind='pie', ax=axes[0,1], autopct='%1.1f%%')
        axes[0,1].set_title('Top 10 Recommended Crops Distribution')
        
        # Soil type distribution
        soil_counts = self.df['soil_type'].value_counts()
        soil_counts.plot(kind='bar', ax=axes[1,0], color='brown', alpha=0.7)
        axes[1,0].set_title('Soil Type Distribution')
        axes[1,0].set_xlabel('Soil Type')
        axes[1,0].set_ylabel('Count')
        axes[1,0].tick_params(axis='x', rotation=45)
        
        # Irrigation type distribution
        irrigation_counts = self.df['irrigation_type'].value_counts()
        irrigation_counts.plot(kind='bar', ax=axes[1,1], color='green', alpha=0.7)
        axes[1,1].set_title('Irrigation Type Distribution')
        axes[1,1].set_xlabel('Irrigation Type')
        axes[1,1].set_ylabel('Count')
        axes[1,1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('notebooks/geographical_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def environmental_analysis(self):
        """Analyze environmental factors"""
        print("\n" + "="*60)
        print("🌡️ ENVIRONMENTAL FACTORS ANALYSIS")
        print("="*60)
        
        # Environmental statistics
        env_cols = ['soil_ph', 'annual_rainfall_mm', 'avg_temp_c', 'avg_humidity_pct']
        print("\n🌍 Environmental Statistics:")
        print(self.df[env_cols].describe())
        
        # Create environmental analysis plots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Temperature distribution
        self.df['avg_temp_c'].hist(bins=30, ax=axes[0,0], color='red', alpha=0.7)
        axes[0,0].set_title('Temperature Distribution')
        axes[0,0].set_xlabel('Average Temperature (°C)')
        axes[0,0].set_ylabel('Frequency')
        
        # Rainfall distribution
        self.df['annual_rainfall_mm'].hist(bins=30, ax=axes[0,1], color='blue', alpha=0.7)
        axes[0,1].set_title('Rainfall Distribution')
        axes[0,1].set_xlabel('Annual Rainfall (mm)')
        axes[0,1].set_ylabel('Frequency')
        
        # Humidity distribution
        self.df['avg_humidity_pct'].hist(bins=30, ax=axes[0,2], color='green', alpha=0.7)
        axes[0,2].set_title('Humidity Distribution')
        axes[0,2].set_xlabel('Average Humidity (%)')
        axes[0,2].set_ylabel('Frequency')
        
        # pH distribution
        self.df['soil_ph'].hist(bins=30, ax=axes[1,0], color='brown', alpha=0.7)
        axes[1,0].set_title('Soil pH Distribution')
        axes[1,0].set_xlabel('Soil pH')
        axes[1,0].set_ylabel('Frequency')
        
        # NPK nutrients
        nutrients = ['nitrogen_kg_ha', 'phosphorus_kg_ha', 'potassium_kg_ha']
        self.df[nutrients].boxplot(ax=axes[1,1])
        axes[1,1].set_title('NPK Nutrients Distribution')
        axes[1,1].set_ylabel('kg/ha')
        axes[1,1].tick_params(axis='x', rotation=45)
        
        # Yield distribution
        self.df['expected_yield_t_ha'].hist(bins=30, ax=axes[1,2], color='orange', alpha=0.7)
        axes[1,2].set_title('Expected Yield Distribution')
        axes[1,2].set_xlabel('Expected Yield (t/ha)')
        axes[1,2].set_ylabel('Frequency')
        
        plt.tight_layout()
        plt.savefig('notebooks/environmental_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def crop_analysis(self):
        """Detailed crop-specific analysis"""
        print("\n" + "="*60)
        print("🌾 CROP-SPECIFIC ANALYSIS")
        print("="*60)
        
        # Crop frequency
        crop_freq = self.df['recommended_crop'].value_counts()
        print(f"\n📊 Crop Frequency:")
        print(crop_freq)
        
        # Average yield by crop
        yield_by_crop = self.df.groupby('recommended_crop')['expected_yield_t_ha'].agg(['mean', 'std', 'count']).round(2)
        yield_by_crop = yield_by_crop.sort_values('mean', ascending=False)
        print(f"\n📈 Average Yield by Crop (sorted by mean yield):")
        print(yield_by_crop)
        
        # Crop by season analysis
        seasonal_crops = self.df.groupby(['sowing_month', 'recommended_crop']).size().unstack(fill_value=0)
        print(f"\n📅 Seasonal Crop Distribution (Top combinations):")
        seasonal_summary = self.df.groupby('sowing_month')['recommended_crop'].value_counts().head(15)
        print(seasonal_summary)
        
        # Visualization
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Crop frequency
        crop_freq.plot(kind='bar', ax=axes[0,0], color='green', alpha=0.8)
        axes[0,0].set_title('Crop Recommendation Frequency')
        axes[0,0].set_xlabel('Crop Type')
        axes[0,0].set_ylabel('Frequency')
        axes[0,0].tick_params(axis='x', rotation=45)
        
        # Yield by crop
        yield_by_crop['mean'].plot(kind='bar', ax=axes[0,1], color='orange', alpha=0.8)
        axes[0,1].set_title('Average Yield by Crop')
        axes[0,1].set_xlabel('Crop Type')
        axes[0,1].set_ylabel('Average Yield (t/ha)')
        axes[0,1].tick_params(axis='x', rotation=45)
        
        # Farm size distribution
        self.df['farm_size_ha'].hist(bins=30, ax=axes[1,0], color='purple', alpha=0.7)
        axes[1,0].set_title('Farm Size Distribution')
        axes[1,0].set_xlabel('Farm Size (hectares)')
        axes[1,0].set_ylabel('Frequency')
        
        # Crop vs irrigation type
        crop_irrigation = pd.crosstab(self.df['recommended_crop'], self.df['irrigation_type'])
        crop_irrigation.plot(kind='bar', stacked=True, ax=axes[1,1], alpha=0.8)
        axes[1,1].set_title('Crop vs Irrigation Type')
        axes[1,1].set_xlabel('Crop Type')
        axes[1,1].set_ylabel('Count')
        axes[1,1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('notebooks/crop_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def correlation_analysis(self):
        """Analyze correlations between numerical features"""
        print("\n" + "="*60)
        print("🔗 CORRELATION ANALYSIS")
        print("="*60)
        
        # Select numerical columns
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        correlation_matrix = self.df[numerical_cols].corr()
        
        print(f"\n📊 Correlation with Expected Yield:")
        yield_corr = correlation_matrix['expected_yield_t_ha'].sort_values(ascending=False)
        print(yield_corr)
        
        # Create correlation heatmap
        plt.figure(figsize=(12, 10))
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.5})
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()
        plt.savefig('notebooks/correlation_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def seasonal_analysis(self):
        """Analyze seasonal patterns"""
        print("\n" + "="*60)
        print("📅 SEASONAL PATTERNS ANALYSIS")
        print("="*60)
        
        # Month mapping for better analysis
        month_order = ['January', 'February', 'March', 'April', 'May', 'June',
                      'July', 'August', 'September', 'October', 'November', 'December']
        
        # Sowing month analysis
        sowing_counts = self.df['sowing_month'].value_counts()
        harvesting_counts = self.df['harvesting_month'].value_counts()
        
        print(f"\n🌱 Sowing Month Distribution:")
        print(sowing_counts)
        
        print(f"\n🌾 Harvesting Month Distribution:")
        print(harvesting_counts)
        
        # Create seasonal visualization
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Sowing months
        sowing_counts.plot(kind='bar', ax=axes[0,0], color='lightgreen', alpha=0.8)
        axes[0,0].set_title('Sowing Month Distribution')
        axes[0,0].set_xlabel('Month')
        axes[0,0].set_ylabel('Count')
        axes[0,0].tick_params(axis='x', rotation=45)
        
        # Harvesting months
        harvesting_counts.plot(kind='bar', ax=axes[0,1], color='gold', alpha=0.8)
        axes[0,1].set_title('Harvesting Month Distribution')
        axes[0,1].set_xlabel('Month')
        axes[0,1].set_ylabel('Count')
        axes[0,1].tick_params(axis='x', rotation=45)
        
        # Crop duration analysis (simplified)
        crop_duration = self.df.groupby('recommended_crop')[['sowing_month', 'harvesting_month']].first()
        
        # Temperature vs humidity by crop
        sns.scatterplot(data=self.df, x='avg_temp_c', y='avg_humidity_pct', 
                       hue='recommended_crop', ax=axes[1,0], alpha=0.6)
        axes[1,0].set_title('Temperature vs Humidity by Crop')
        axes[1,0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Rainfall vs yield
        sns.scatterplot(data=self.df, x='annual_rainfall_mm', y='expected_yield_t_ha',
                       hue='recommended_crop', ax=axes[1,1], alpha=0.6)
        axes[1,1].set_title('Rainfall vs Expected Yield')
        axes[1,1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        plt.savefig('notebooks/seasonal_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_insights(self):
        """Generate key insights from the analysis"""
        print("\n" + "="*60)
        print("💡 KEY INSIGHTS & RECOMMENDATIONS")
        print("="*60)
        
        insights = []
        
        # Dataset insights
        insights.append(f"📊 Dataset covers {self.df['state'].nunique()} Indian states with {len(self.df)} records")
        insights.append(f"🌾 {self.df['recommended_crop'].nunique()} different crop types are recommended")
        
        # Top crop
        top_crop = self.df['recommended_crop'].value_counts().index[0]
        top_crop_count = self.df['recommended_crop'].value_counts().iloc[0]
        insights.append(f"🥇 Most recommended crop: {top_crop} ({top_crop_count} records)")
        
        # Yield insights
        high_yield_crop = self.df.groupby('recommended_crop')['expected_yield_t_ha'].mean().idxmax()
        high_yield_value = self.df.groupby('recommended_crop')['expected_yield_t_ha'].mean().max()
        insights.append(f"📈 Highest average yield: {high_yield_crop} ({high_yield_value:.2f} t/ha)")
        
        # Environmental insights
        temp_range = f"{self.df['avg_temp_c'].min():.1f}°C to {self.df['avg_temp_c'].max():.1f}°C"
        insights.append(f"🌡️ Temperature range: {temp_range}")
        
        rainfall_range = f"{self.df['annual_rainfall_mm'].min():.0f}mm to {self.df['annual_rainfall_mm'].max():.0f}mm"
        insights.append(f"🌧️ Rainfall range: {rainfall_range}")
        
        # Soil insights
        dominant_soil = self.df['soil_type'].value_counts().index[0]
        insights.append(f"🌍 Most common soil type: {dominant_soil}")
        
        # Irrigation insights
        dominant_irrigation = self.df['irrigation_type'].value_counts().index[0]
        insights.append(f"💧 Most common irrigation: {dominant_irrigation}")
        
        print("\n".join(insights))
        
        print(f"\n🎯 RECOMMENDATIONS FOR MODEL DEVELOPMENT:")
        print("1. Focus on feature engineering for seasonal patterns")
        print("2. Consider crop-specific models for yield prediction")
        print("3. Include geographical clustering for regional variations")
        print("4. Balance dataset if certain crops are underrepresented")
        print("5. Explore interaction features between climate and soil")
    
    def run_complete_eda(self):
        """Run complete EDA pipeline"""
        self.basic_info()
        self.missing_values_analysis()
        self.geographical_analysis()
        self.environmental_analysis()
        self.crop_analysis()
        self.correlation_analysis()
        self.seasonal_analysis()
        self.generate_insights()
        
        print(f"\n🎉 EDA Complete! All visualizations saved to 'notebooks/' directory")

if __name__ == "__main__":
    # Run EDA
    eda = CropDataEDA('data/crop_data.csv')
    eda.run_complete_eda()