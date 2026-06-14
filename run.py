#!/usr/bin/env python3
"""
Indian Stock Market Analysis Platform
Run with: python run.py
"""

import subprocess
import sys
import os

def check_and_install_requirements():
    """Check and install required packages"""
    try:
        import fastapi
        print("✅ Required packages already installed")
    except ImportError:
        print("📦 Installing required packages...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Installation complete!")

def run_server():
    """Run the FastAPI server"""
    print("\n" + "="*60)
    print("🚀 Indian Stock Market Analysis Platform")
    print("="*60)
    print("\n✅ Virtual Environment Active")
    print(f"📁 Python: {sys.executable}")
    print("\n🌐 Starting server...")
    print("📊 Dashboard URL: http://localhost:8000/dashboard")
    print("📚 API Documentation: http://localhost:8000/docs")
    print("🔍 Health Check: http://localhost:8000/api/health")
    print("\n⚠️  Press Ctrl+C to stop the server\n")
    
    # Run the server
    try:
        subprocess.run([sys.executable, "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--reload"])
    except KeyboardInterrupt:
        print("\n\n👋 Server stopped. Goodbye!")

if __name__ == "__main__":
    check_and_install_requirements()
    run_server()