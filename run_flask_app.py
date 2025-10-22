#!/usr/bin/env python3
"""
Crop Recommendation System - Application Launcher

Simple launcher script for the Flask web application.
"""

import subprocess
import sys
import os

def main():
    """Launch the Flask crop recommendation application"""
    print("Starting Crop Recommendation System...")
    print("="*50)
    
    # Change to the correct directory
    app_dir = os.path.join(os.path.dirname(__file__), 'src', 'web_app')
    
    try:
        # Launch Flask application
        print("Launching Flask application...")
        print("Access URL: http://localhost:5000")
        print("Press Ctrl+C to stop the server")
        print("="*50)
        
        subprocess.run([sys.executable, 'flask_app.py'], cwd=app_dir)
        
    except KeyboardInterrupt:
        print("\nApplication stopped by user")
    except Exception as e:
        print(f"Error starting application: {e}")
        print("Make sure you have installed the requirements:")
        print("   pip install -r requirements.txt")

if __name__ == '__main__':
    main()
