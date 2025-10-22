"""
Test suite for Flask Crop Recommendation Application

Tests the Flask web application endpoints and functionality.
"""

import pytest
import json
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src', 'web_app'))

from flask_app import app

@pytest.fixture
def client():
    """Create a test client for the Flask application"""
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

def test_index_page(client):
    """Test the main index page loads correctly"""
    response = client.get('/')
    assert response.status_code == 200
    assert b'Crop Recommendation System' in response.data
    assert b'Farm Parameters Input' in response.data

def test_about_page(client):
    """Test the about page loads correctly"""
    response = client.get('/about')
    assert response.status_code == 200
    assert b'About Our System' in response.data
    assert b'Technology Stack' in response.data

def test_health_endpoint(client):
    """Test the health check endpoint"""
    response = client.get('/health')
    assert response.status_code == 200
    
    data = json.loads(response.data)
    assert data['status'] == 'healthy'
    assert 'models_loaded' in data
    assert data['service'] == 'Crop Recommendation System'

def test_api_predict_endpoint(client):
    """Test the API prediction endpoint"""
    test_data = {
        'state': 'Punjab',
        'soil_type': 'Alluvial',
        'soil_ph': 7.0,
        'nitrogen_kg_ha': 200,
        'phosphorus_kg_ha': 50,
        'potassium_kg_ha': 250,
        'annual_rainfall_mm': 1200,
        'avg_temp_c': 25.0,
        'avg_humidity_pct': 70,
        'irrigation_type': 'Canal',
        'previous_crop': 'Wheat',
        'farm_size_ha': 2.5,
        'sowing_month': 'June',
        'harvesting_month': 'October'
    }
    
    response = client.post('/api/predict',
                          data=json.dumps(test_data),
                          content_type='application/json')
    
    assert response.status_code == 200
    
    data = json.loads(response.data)
    assert 'recommended_crop' in data
    assert 'expected_yield' in data
    assert 'confidence' in data
    assert 'probabilities' in data
    assert data['status'] == 'success'
    
    # Validate data types
    assert isinstance(data['recommended_crop'], str)
    assert isinstance(data['expected_yield'], (int, float))
    assert isinstance(data['confidence'], (int, float))
    assert isinstance(data['probabilities'], dict)

def test_api_predict_missing_data(client):
    """Test API prediction with missing data"""
    incomplete_data = {
        'state': 'Punjab',
        'soil_type': 'Alluvial'
        # Missing required fields
    }
    
    response = client.post('/api/predict',
                          data=json.dumps(incomplete_data),
                          content_type='application/json')
    
    # Should handle missing data gracefully
    assert response.status_code in [400, 500]

def test_web_form_prediction(client):
    """Test the web form prediction"""
    form_data = {
        'state': 'Maharashtra',
        'soil_type': 'Black (Vertisol)',
        'soil_ph': '7.5',
        'nitrogen_kg_ha': '150',
        'phosphorus_kg_ha': '60',
        'potassium_kg_ha': '180',
        'annual_rainfall_mm': '800',
        'avg_temp_c': '28.0',
        'avg_humidity_pct': '65',
        'irrigation_type': 'Rainfed',
        'previous_crop': 'Cotton',
        'farm_size_ha': '3.0',
        'sowing_month': 'June',
        'harvesting_month': 'December'
    }
    
    response = client.post('/predict', data=form_data)
    
    # Should redirect to results page or show results
    assert response.status_code in [200, 302]

def test_invalid_routes(client):
    """Test invalid routes return 404"""
    response = client.get('/nonexistent')
    assert response.status_code == 404

def test_api_predict_edge_cases(client):
    """Test API with edge case values"""
    edge_case_data = {
        'state': 'Rajasthan',  # Arid region
        'soil_type': 'Sandy',
        'soil_ph': 8.0,  # High pH
        'nitrogen_kg_ha': 50,   # Low nitrogen
        'phosphorus_kg_ha': 10,  # Low phosphorus
        'potassium_kg_ha': 100,  # Low potassium
        'annual_rainfall_mm': 200,  # Very low rainfall
        'avg_temp_c': 35.0,  # High temperature
        'avg_humidity_pct': 30,  # Low humidity
        'irrigation_type': 'Drip',
        'previous_crop': 'Fallow',
        'farm_size_ha': 0.5,  # Small farm
        'sowing_month': 'March',
        'harvesting_month': 'June'
    }
    
    response = client.post('/api/predict',
                          data=json.dumps(edge_case_data),
                          content_type='application/json')
    
    assert response.status_code == 200
    data = json.loads(response.data)
    assert data['status'] == 'success'

if __name__ == '__main__':
    pytest.main([__file__, '-v'])