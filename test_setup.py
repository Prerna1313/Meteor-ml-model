"""
Setup Verification Script
Run this FIRST to check if everything is installed correctly
"""

import sys
import os
from pathlib import Path

def test_python_version():
    """Check Python version"""
    print("\n" + "="*60)
    print("CHECKING PYTHON VERSION")
    print("="*60)
    
    version = sys.version_info
    if version.major == 3 and version.minor >= 9:
        print(f"✓ Python {version.major}.{version.minor}.{version.micro} - OK")
        return True
    else:
        print(f"✗ Python {version.major}.{version.minor} - Need Python 3.9+")
        return False

def test_package_imports():
    """Test if all required packages can be imported"""
    print("\n" + "="*60)
    print("CHECKING PACKAGE INSTALLATIONS")
    print("="*60)
    
    packages = {
        'numpy': 'numpy',
        'pandas': 'pandas',
        'matplotlib': 'matplotlib.pyplot',
        'seaborn': 'seaborn',
        'sklearn': 'scikit-learn',
        'tensorflow': 'tensorflow',
        'requests': 'requests',
        'fastapi': 'fastapi',
        'dotenv': 'python-dotenv',
        'folium': 'folium',
        'plotly': 'plotly'
    }
    
    all_good = True
    
    for module_name, package_name in packages.items():
        try:
            __import__(module_name)
            print(f"✓ {package_name:25s} OK")
        except ImportError:
            print(f"✗ {package_name:25s} MISSING")
            all_good = False
    
    return all_good

def test_folder_structure():
    """Check if all required folders exist"""
    print("\n" + "="*60)
    print("CHECKING FOLDER STRUCTURE")
    print("="*60)
    
    folders = [
        'data',
        'data/raw',
        'data/processed',
        'models',
        'src',
        'src/data_collection',
        'src/ml_models',
        'src/api',
        'notebooks'
    ]
    
    all_exist = True
    
    for folder in folders:
        path = Path(folder)
        if path.exists():
            print(f"✓ {folder:30s} EXISTS")
        else:
            print(f"✗ {folder:30s} MISSING - Creating...")
            path.mkdir(parents=True, exist_ok=True)
            all_exist = False
    
    return True  # We create them if missing

def test_env_file():
    """Check if .env file exists"""
    print("\n" + "="*60)
    print("CHECKING ENVIRONMENT CONFIGURATION")
    print("="*60)
    
    env_path = Path('.env')
    
    if env_path.exists():
        print("✓ .env file exists")
        
        # Check if API key is set
        from dotenv import load_dotenv
        load_dotenv()
        
        api_key = os.getenv('NASA_API_KEY')
        if api_key and api_key != 'YOUR_NASA_API_KEY_HERE':
            print(f"✓ NASA_API_KEY is set: {api_key[:10]}...")
            return True
        else:
            print("⚠️  NASA_API_KEY not set or using placeholder")
            print("   Edit .env file and add your NASA API key")
            return False
    else:
        print("✗ .env file missing")
        print("\nCreating .env template...")
        
        with open('.env', 'w') as f:
            f.write("# NASA API Configuration\n")
            f.write("# Get your free key at: https://api.nasa.gov/\n")
            f.write("NASA_API_KEY=YOUR_NASA_API_KEY_HERE\n")
        
        print("✓ .env file created")
        print("⚠️  IMPORTANT: Edit .env and add your NASA API key!")
        return False

def test_nasa_api():
    """Test NASA API connection"""
    print("\n" + "="*60)
    print("TESTING NASA API CONNECTION")
    print("="*60)
    
    try:
        import requests
        from dotenv import load_dotenv
        load_dotenv()
        
        api_key = os.getenv('NASA_API_KEY', 'DEMO_KEY')
        
        print(f"Using API key: {api_key[:10]}...")
        print("Fetching asteroid data...")
        
        response = requests.get(
            "https://api.nasa.gov/neo/rest/v1/feed",
            params={
                'start_date': '2024-01-01',
                'end_date': '2024-01-01',
                'api_key': api_key
            },
            timeout=10
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"✓ NASA API connection successful!")
            print(f"  Found {data['element_count']} asteroids on 2024-01-01")
            
            if api_key == 'DEMO_KEY':
                print("  ⚠️  Using DEMO_KEY (30 requests/hour limit)")
            
            return True
        else:
            print(f"✗ NASA API error: {response.status_code}")
            print(f"  {response.text[:200]}")
            return False
            
    except Exception as e:
        print(f"✗ Error testing NASA API: {e}")
        return False

def test_usgs_api():
    """Test USGS API connection"""
    print("\n" + "="*60)
    print("TESTING USGS API CONNECTION")
    print("="*60)
    
    try:
        import requests
        
        print("Fetching earthquake data...")
        
        response = requests.get(
            "https://earthquake.usgs.gov/fdsnws/event/1/query",
            params={
                'format': 'geojson',
                'limit': 1,
                'minmagnitude': 5.0
            },
            timeout=10
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"✓ USGS API connection successful!")
            print(f"  Retrieved earthquake data")
            print(f"  No API key needed - completely free!")
            return True
        else:
            print(f"✗ USGS API error: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"✗ Error testing USGS API: {e}")
        return False

def create_init_files():
    """Create __init__.py files for Python packages"""
    print("\n" + "="*60)
    print("CREATING PYTHON PACKAGE FILES")
    print("="*60)
    
    init_files = [
        'src/__init__.py',
        'src/data_collection/__init__.py',
        'src/ml_models/__init__.py',
        'src/api/__init__.py'
    ]
    
    for init_file in init_files:
        path = Path(init_file)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            print(f"✓ Created {init_file}")
        else:
            print(f"  {init_file} already exists")

def run_all_tests():
    """Run all setup tests"""
    print("="*60)
    print("METEOR IMPACT PROJECT - SETUP VERIFICATION")
    print("="*60)
    
    results = {
        'Python Version': test_python_version(),
        'Packages': test_package_imports(),
        'Folders': test_folder_structure(),
        'Environment': test_env_file(),
        'NASA API': test_nasa_api(),
        'USGS API': test_usgs_api()
    }
    
    create_init_files()
    
    # Summary
    print("\n" + "="*60)
    print("SETUP VERIFICATION SUMMARY")
    print("="*60)
    
    all_passed = True
    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{test_name:20s} {status}")
        if not passed:
            all_passed = False
    
    print("="*60)
    
    if all_passed:
        print("\n🎉 ALL TESTS PASSED! You're ready to go!")
        print("\nNext steps:")
        print("1. Test individual modules:")
        print("   python test_orbital_mechanics.py")
        print("2. Collect data:")
        print("   python src/ml_models/data_integration_pipeline.py")
        print("3. Train ML models:")
        print("   python src/ml_models/integrated_ml_trainer.py")
    else:
        print("\n⚠️  Some tests failed. Please fix the issues above.")
        print("\nCommon fixes:")
        print("- Install missing packages: pip install -r requirements.txt")
        print("- Set NASA API key in .env file")
        print("- Check internet connection for API tests")
    
    print("="*60)
    
    return all_passed

if __name__ == "__main__":
    run_all_tests()