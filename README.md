# 🌾 Crop Recommendation System using Machine Learning

## 🎯 Project Overview
This project implements an intelligent crop recommendation system for Indian agriculture using machine learning techniques. The system predicts the most suitable crop and expected yield based on environmental factors, soil conditions, and agricultural parameters.

## ✨ Key Features
- **🎯 Crop Recommendation**: AI-powered crop selection with 90%+ accuracy
- **📊 Yield Prediction**: Expected harvest prediction with R² = 0.979
- **🌐 Web Interface**: User-friendly Flask web application with API support
- **📍 Geographic Coverage**: 28 Indian states and 104 districts
- **🌾 Crop Support**: 8 major Indian crops (Makka, Sabziyaan, Ganna, etc.)
- **💧 Multi-factor Analysis**: Considers 109+ features including climate, soil, and farming practices

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip package manager

### Installation
```bash
# 1. Navigate to project directory
cd "CRS 3"

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Flask web application
python src/web_app/flask_app.py

# 4. Open browser and go to: http://localhost:5000
```

## 📊 Model Performance

| Model Type | Metric | Score |
|------------|--------|---------|
| Crop Classification | Accuracy | **90.0%** |
| Crop Classification | F1-Score | **89%** |
| Yield Prediction | R² Score | **97.9%** |
| Yield Prediction | RMSE | **5.19 t/ha** |

## 🌾 Supported Crops

| Crop | Hindi Name | Avg Yield (t/ha) | Samples |
|------|------------|------------------|----------|
| **Makka** | मक्का (Maize) | 5.5 | 774 |
| **Sabziyaan** | सब्जियां (Vegetables) | 27.2 | 355 |
| **Ganna** | गन्ना (Sugarcane) | 110.0 | 270 |
| **Moongfali** | मूंगफली (Groundnut) | 2.8 | 168 |
| **Cotton** | कपास | 1.9 | 161 |
| **Rice** | चावल | 4.7 | 125 |
| **Dal** | दाल (Pulses) | 1.6 | 117 |
| **Wheat** | गेहूं | 4.2 | 30 |

## 🏗️ Project Structure
```
📦 CRS 3/
├── 📁 data/                    # Dataset and processed data
│   └── crop_data.csv          # Agricultural dataset (2,000 records)
├── 📁 src/                    # Source code modules
│   ├── 📁 data_processing/    # Data preprocessing pipeline
│   │   └── preprocessor.py   # Feature engineering & data transformation
│   ├── 📁 models/            # Machine learning models
│   │   └── baseline_models.py # Baseline model implementations
│   └── 📁 web_app/          # Web application
│       └── flask_app.py     # Flask application interface
├── 📁 notebooks/             # Analysis and exploration
│   ├── basic_eda.py         # Exploratory data analysis
│   └── 01_exploratory_data_analysis.py # Comprehensive EDA
├── 📁 models/                # Saved models and preprocessors
│   ├── preprocessor.joblib   # Data preprocessing pipeline
│   ├── crop_encoder.joblib   # Crop label encoder
│   └── best_baseline_*.joblib # Trained ML models
├── 📁 docs/                  # Project documentation
│   ├── PROJECT_DOCUMENTATION.md # Technical documentation
│   └── USER_GUIDE.md        # User manual
├── 📁 tests/                 # Unit tests (future)
├── requirements.txt          # Python dependencies
├── README.md                # This file
└── run_app.py               # Application launcher
```

## 🔬 Technology Stack

### Core Technologies
- **Python 3.10**: Primary programming language
- **Scikit-learn**: Machine learning framework
- **Pandas & NumPy**: Data manipulation and analysis
- **Flask**: Python web framework
- **Bootstrap 5**: Responsive UI framework
- **Plotly**: Interactive visualizations
- **Joblib**: Model serialization

### Machine Learning Models
- **Random Forest**: Best performer (90% accuracy)
- **Logistic Regression**: Good interpretability (85% accuracy)
- **K-Nearest Neighbors**: Pattern matching approach
- **Naive Bayes**: Probabilistic classification

## 📱 Web Application Features

### Input Interface
- **Location Selection**: 28 Indian states
- **Soil Parameters**: Type, pH, nutrient levels (N-P-K)
- **Environmental Data**: Temperature, rainfall, humidity
- **Agricultural Context**: Irrigation, previous crop, farm size
- **Seasonal Planning**: Sowing and harvesting months

### Output & Insights
- **Primary Recommendation**: Most suitable crop
- **Confidence Score**: Prediction reliability (0-100%)
- **Expected Yield**: Tonnes per hectare
- **Revenue Estimation**: Expected income per hectare
- **Alternative Options**: Other suitable crops with probabilities
- **Interactive Charts**: Probability distributions and comparisons

## 🌍 Geographic & Environmental Coverage

### Regional Distribution
- **North India**: Punjab, Haryana, UP, Uttarakhand
- **South India**: Tamil Nadu, Karnataka, Kerala, Andhra Pradesh
- **East India**: West Bengal, Odisha, Jharkhand, Bihar
- **West India**: Maharashtra, Gujarat, Rajasthan, Goa
- **Northeast**: Assam, Meghalaya, Manipur, Mizoram, Nagaland
- **Central**: Madhya Pradesh, Chhattisgarh

### Environmental Ranges
- **Temperature**: 11.5°C - 36.0°C
- **Rainfall**: 150mm - 2,528mm annually
- **Soil pH**: 5.0 - 8.0
- **Humidity**: 20% - 97%
- **Farm Sizes**: 0.1 - 20 hectares

## 🎯 Usage Examples

### For Farmers
```
1. Select your state and soil type
2. Input current soil nutrient levels
3. Provide local climate data
4. Specify irrigation and previous crop
5. Get instant crop recommendation with yield prediction
```

### For Agricultural Advisors
```
1. Use for multiple farmers in a region
2. Compare different scenarios
3. Plan crop rotation strategies
4. Assess yield potential across crops
```

## 📈 Business Impact

### Benefits for Farmers
- **🎯 Informed Decisions**: Data-driven crop selection
- **📊 Yield Optimization**: Maximize agricultural output
- **💰 Revenue Planning**: Predict expected income
- **🌱 Risk Reduction**: Better crop-environment matching

### Agricultural Sector Impact
- **🚀 Productivity Enhancement**: Optimized land utilization
- **🌿 Sustainable Farming**: Environment-conscious recommendations
- **📱 Digital Transformation**: Technology adoption in agriculture
- **📚 Knowledge Sharing**: Best practices dissemination

## 🔮 Future Enhancements

### Advanced Models (Planned)
- **XGBoost**: Gradient boosting implementation
- **Neural Networks**: Deep learning for complex patterns
- **Ensemble Methods**: Combining multiple algorithms

### Additional Features (Planned)
- **Weather Integration**: Real-time weather API
- **Market Price Prediction**: Economic optimization
- **Disease & Pest Alerts**: Integrated crop protection
- **Mobile Application**: Android/iOS apps

## 🏆 Achievements

✅ **90%+ Prediction Accuracy** for crop recommendations  
✅ **98% R² Score** for yield predictions  
✅ **Interactive Web Interface** with real-time predictions  
✅ **Comprehensive Coverage** of 28 Indian states  
✅ **Production-Ready System** with user-friendly interface  
✅ **Agile Development** with iterative improvements  

## 📖 Documentation

- **[Technical Documentation](docs/PROJECT_DOCUMENTATION.md)**: Detailed project analysis
- **[User Guide](docs/USER_GUIDE.md)**: Complete usage instructions
- **[API Documentation]**: Model usage and integration guide

## 🤝 Contributing

### Development Setup
```bash
# Clone the repository
git clone <repository-url>

# Install development dependencies
pip install -r requirements.txt

# Run tests
python -m pytest tests/

# Start development server
python src/web_app/flask_app.py
```

### Areas for Contribution
- **Model Improvements**: Advanced algorithms, hyperparameter tuning
- **Feature Engineering**: New agricultural indicators
- **UI/UX Enhancements**: Better user interface design
- **Testing**: Unit tests, integration tests
- **Documentation**: Code documentation, tutorials

## 📞 Support & Contact

### Getting Help
- **Technical Issues**: Check documentation and troubleshooting guide
- **Feature Requests**: Submit via GitHub issues
- **Collaboration**: Contact development team

### Resources
- **Live Demo**: http://localhost:5000 (after installation)
- **Documentation**: Complete in `docs/` directory
- **Source Code**: Fully commented and modular

---

## 🚀 Quick Commands

```bash
# Install and run in one go
pip install -r requirements.txt && python src/web_app/flask_app.py

# Run data analysis
python quick_analysis.py

# Train models from scratch
python src/models/baseline_models.py

# Launch with custom port
FLASK_RUN_PORT=8502 python src/web_app/flask_app.py
```