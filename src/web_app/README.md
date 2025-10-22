# Flask Crop Recommendation System

## Overview
A Flask-based web application for crop recommendation and yield prediction using machine learning models trained on Indian agricultural data.

## Features
- **Web Interface**: Modern, responsive UI built with Bootstrap 5
- **API Endpoints**: RESTful API for integration with other systems
- **Real-time Predictions**: Instant crop recommendations and yield forecasts
- **Interactive Visualizations**: Plotly.js charts for probability distributions
- **Mobile Responsive**: Works seamlessly on desktop and mobile devices

## Technology Stack
- **Backend**: Flask (Python 3.10)
- **Frontend**: Bootstrap 5, Font Awesome, Plotly.js
- **Machine Learning**: Scikit-learn, Random Forest, 90% accuracy
- **Data Processing**: Pandas, NumPy, 213 engineered features

## Installation

1. **Clone the repository:**
   ```bash
   cd "e:\5th Sem\CRS 3"
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Flask application:**
   ```bash
   cd src/web_app
   python flask_app.py
   ```

4. **Access the application:**
   - Web Interface: http://localhost:5000
   - API Health Check: http://localhost:5000/health
   - About Page: http://localhost:5000/about

## API Usage

### Prediction Endpoint
**POST** `/api/predict`

**Request Body:**
```json
{
    "state": "Punjab",
    "soil_type": "Alluvial",
    "soil_ph": 7.0,
    "nitrogen_kg_ha": 200,
    "phosphorus_kg_ha": 50,
    "potassium_kg_ha": 250,
    "annual_rainfall_mm": 1200,
    "avg_temp_c": 25.0,
    "avg_humidity_pct": 70,
    "irrigation_type": "Canal",
    "previous_crop": "Wheat",
    "farm_size_ha": 2.5,
    "sowing_month": "June",
    "harvesting_month": "October"
}
```

**Response:**
```json
{
    "recommended_crop": "Sabziyaan",
    "expected_yield": 29.09,
    "confidence": 0.70,
    "probabilities": {
        "Sabziyaan": 0.70,
        "Rice": 0.15,
        "Wheat": 0.10,
        "Cotton": 0.05
    },
    "status": "success"
}
```

### Health Check Endpoint
**GET** `/health`

**Response:**
```json
{
    "status": "healthy",
    "models_loaded": true,
    "service": "Crop Recommendation System"
}
```

## Model Performance
- **Classification Accuracy**: 90% (Random Forest)
- **Regression R²**: 0.979 (Random Forest)
- **Coverage**: 28 Indian states, 8 major crops
- **Dataset Size**: 2000+ agricultural samples

## Project Structure
```
src/web_app/
├── flask_app.py          # Main Flask application
├── templates/            # Jinja2 HTML templates
│   ├── base.html        # Base template with common layout
│   ├── index.html       # Main input form page
│   ├── results.html     # Results display page
│   └── about.html       # About page with system info
├── static/              # Static assets (CSS, JS, images)
│   └── style.css        # Custom CSS styles
└── README.md            # This file
```

## Supported Crops
- Cotton
- Dal (Pulses)
- Ganna (Sugarcane)
- Makka (Maize/Corn)
- Moongfali (Groundnut)
- Rice
- Sabziyaan (Vegetables)
- Wheat

## Supported States
All 28 Indian states are supported with region-specific recommendations.

## Development

### Running in Development Mode
```bash
export FLASK_ENV=development
python flask_app.py
```

### Testing API with curl
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"state": "Punjab", "soil_type": "Alluvial", "soil_ph": 7.0, ...}'
```

## Deployment Considerations

### Production Deployment
For production deployment, use a proper WSGI server like Gunicorn:

```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 flask_app:app
```

### Environment Variables
Set the following environment variables in production:
- `FLASK_ENV=production`
- `SECRET_KEY=your-secret-key`

## Migration from Streamlit

This Flask application replaces the previous Streamlit version with the following improvements:

### Advantages of Flask over Streamlit:
1. **Better Control**: Full control over HTML/CSS and user experience
2. **API Support**: Built-in RESTful API endpoints for integration
3. **Scalability**: Better suited for production deployment
4. **Customization**: Complete freedom in UI/UX design
5. **Performance**: Lighter weight and faster response times
6. **Integration**: Easier to integrate with existing web systems

### Key Differences:
- **URLs**: Flask uses traditional routing vs Streamlit's single-page app
- **State Management**: Flask uses session/forms vs Streamlit's widget state
- **Styling**: Bootstrap CSS vs Streamlit's built-in components
- **Deployment**: Standard web server deployment vs Streamlit hosting

## Future Enhancements
- User authentication and session management
- Database integration for storing predictions
- Batch prediction upload via CSV
- Advanced analytics and reporting
- Mobile app integration via API
- Real-time weather data integration

## Support
For issues and questions, please refer to the project documentation or contact the development team.

---
**Built with ❤️ using Flask and Machine Learning**