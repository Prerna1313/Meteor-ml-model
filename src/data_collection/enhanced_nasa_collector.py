"""
Enhanced NASA Data Collector
Uses NASA NEO API with secure API key handling
"""

import requests
import pandas as pd
import json
from datetime import datetime, timedelta
import numpy as np
import time
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class EnhancedNASACollector:
    def __init__(self, api_key=None):
        """Initialize NASA API collector"""
        
        # Get API key from environment variable
        if api_key is None:
            api_key = os.getenv('NASA_API_KEY', 'DEMO_KEY')
        
        self.api_key = api_key
        
        # Show API key status
        if self.api_key == 'DEMO_KEY':
            print("⚠️  Using DEMO_KEY (limited: 30 req/hour, 50 req/day)")
            print("   Get free key at: https://api.nasa.gov/")
        else:
            print(f"✓ Using NASA API key: {self.api_key[:10]}...")
        
        # API endpoints
        self.neo_feed_url = "https://api.nasa.gov/neo/rest/v1/feed"
        self.neo_lookup_url = "https://api.nasa.gov/neo/rest/v1/neo/"
        self.neo_browse_url = "https://api.nasa.gov/neo/rest/v1/neo/browse"
        self.sbdb_url = "https://ssd-api.jpl.nasa.gov/sbdb.api"
        self.comet_data_url = "https://data.nasa.gov/resource/b67r-rgxc.json"
        
        # Rate limiting
        self.last_request_time = 0
        self.min_request_interval = 1.0  # 1 second between requests
    
    def _rate_limit(self):
        """Ensure we don't exceed rate limits"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        if time_since_last < self.min_request_interval:
            sleep_time = self.min_request_interval - time_since_last
            time.sleep(sleep_time)
        
        self.last_request_time = time.time()
    
    def _make_request(self, url, params=None):
        """Make API request with error handling"""
        self._rate_limit()
        
        try:
            response = requests.get(url, params=params, timeout=30)
            
            # Handle rate limit
            if response.status_code == 429:
                print("⚠️  Rate limit hit. Waiting 60 seconds...")
                time.sleep(60)
                return self._make_request(url, params)
            
            return response
            
        except requests.exceptions.Timeout:
            print("⚠️  Request timeout. Retrying...")
            time.sleep(5)
            return self._make_request(url, params)
        except Exception as e:
            print(f"❌ Request error: {e}")
            return None
    
    def get_asteroid_feed(self, start_date=None, end_date=None):
        """
        Get asteroid feed from NASA NEO API
        Max 7 days per request
        """
        if not start_date:
            start_date = datetime.now().strftime('%Y-%m-%d')
        if not end_date:
            # NASA allows max 7 days
            end_date = (datetime.now() + timedelta(days=7)).strftime('%Y-%m-%d')
        
        params = {
            'start_date': start_date,
            'end_date': end_date,
            'api_key': self.api_key
        }
        
        print(f"\nFetching asteroids from {start_date} to {end_date}...")
        
        response = self._make_request(self.neo_feed_url, params=params)
        
        if response and response.status_code == 200:
            data = response.json()
            print(f"✓ Found {data['element_count']} asteroids")
            return self.parse_neo_feed(data)
        else:
            if response:
                print(f"❌ Error {response.status_code}: {response.text[:200]}")
            return None
    
    def get_asteroid_feed_extended(self, days=30):
        """
        Get extended asteroid feed by making multiple requests
        """
        all_asteroids = []
        
        current_date = datetime.now()
        
        # Split into 7-day chunks
        for i in range(0, days, 7):
            start = current_date + timedelta(days=i)
            end = start + timedelta(days=min(7, days - i))
            
            df = self.get_asteroid_feed(
                start.strftime('%Y-%m-%d'),
                end.strftime('%Y-%m-%d')
            )
            
            if df is not None:
                all_asteroids.append(df)
            
            # Be nice to the API
            time.sleep(2)
        
        if all_asteroids:
            combined = pd.concat(all_asteroids, ignore_index=True)
            print(f"\n✓ Total collected: {len(combined)} asteroids over {days} days")
            return combined
        
        return None
    
    def lookup_asteroid(self, asteroid_id):
        """Look up specific asteroid by ID"""
        url = f"{self.neo_lookup_url}{asteroid_id}"
        params = {'api_key': self.api_key}
        
        print(f"\nLooking up asteroid {asteroid_id}...")
        
        response = self._make_request(url, params=params)
        
        if response and response.status_code == 200:
            print(f"✓ Found asteroid data")
            return response.json()
        else:
            print(f"❌ Asteroid {asteroid_id} not found")
            return None
    
    def get_small_body_data(self, object_name):
        """Get detailed data from JPL Small-Body Database"""
        params = {
            'sstr': object_name,
            'phys-par': 'true',
            'orbit': 'true',
            'full-prec': 'true'
        }
        
        print(f"\nQuerying JPL SBDB for {object_name}...")
        response = self._make_request(self.sbdb_url, params=params)
        
        if response and response.status_code == 200:
            print(f"✓ Retrieved SBDB data")
            return response.json()
        
        return None
    
    def get_near_earth_comets(self):
        """Get Near-Earth Comets data"""
        print("\nFetching Near-Earth Comets...")
        
        response = self._make_request(self.comet_data_url)
        
        if response and response.status_code == 200:
            comets = response.json()
            print(f"✓ Found {len(comets)} comets")
            return pd.DataFrame(comets)
        
        return None
    
    def parse_neo_feed(self, data):
        """Parse NASA NEO feed into DataFrame"""
        asteroids_list = []
        
        for date in data['near_earth_objects']:
            for neo in data['near_earth_objects'][date]:
                
                orbital_data = neo.get('orbital_data', {})
                close_approaches = neo.get('close_approach_data', [])
                closest = close_approaches[0] if close_approaches else {}
                
                asteroid_info = {
                    # Basic info
                    'id': neo['id'],
                    'name': neo['name'],
                    'nasa_jpl_url': neo['nasa_jpl_url'],
                    
                    # Physical properties
                    'diameter_min_m': neo['estimated_diameter']['meters']['estimated_diameter_min'],
                    'diameter_max_m': neo['estimated_diameter']['meters']['estimated_diameter_max'],
                    'absolute_magnitude_h': neo['absolute_magnitude_h'],
                    
                    # Hazard status
                    'is_potentially_hazardous': neo['is_potentially_hazardous_asteroid'],
                    
                    # Orbital elements (Keplerian)
                    'eccentricity': self._safe_float(orbital_data.get('eccentricity')),
                    'semi_major_axis': self._safe_float(orbital_data.get('semi_major_axis')),
                    'inclination': self._safe_float(orbital_data.get('inclination')),
                    'ascending_node_longitude': self._safe_float(orbital_data.get('ascending_node_longitude')),
                    'orbital_period': self._safe_float(orbital_data.get('orbital_period')),
                    'perihelion_distance': self._safe_float(orbital_data.get('perihelion_distance')),
                    'perihelion_argument': self._safe_float(orbital_data.get('perihelion_argument')),
                    'aphelion_distance': self._safe_float(orbital_data.get('aphelion_distance')),
                    'mean_anomaly': self._safe_float(orbital_data.get('mean_anomaly')),
                    'mean_motion': self._safe_float(orbital_data.get('mean_motion')),
                    
                    # Orbit quality
                    'orbit_uncertainty': self._safe_int(orbital_data.get('orbit_uncertainty')),
                    'minimum_orbit_intersection': self._safe_float(orbital_data.get('minimum_orbit_intersection')),
                    'jupiter_tisserand_invariant': self._safe_float(orbital_data.get('jupiter_tisserand_invariant')),
                    
                    # Close approach data
                    'close_approach_date': closest.get('close_approach_date', ''),
                    'relative_velocity_km_s': self._safe_float(closest.get('relative_velocity', {}).get('kilometers_per_second')),
                    'relative_velocity_km_h': self._safe_float(closest.get('relative_velocity', {}).get('kilometers_per_hour')),
                    'miss_distance_astronomical': self._safe_float(closest.get('miss_distance', {}).get('astronomical')),
                    'miss_distance_lunar': self._safe_float(closest.get('miss_distance', {}).get('lunar')),
                    'miss_distance_km': self._safe_float(closest.get('miss_distance', {}).get('kilometers')),
                    'orbiting_body': closest.get('orbiting_body', 'Earth'),
                }
                
                asteroids_list.append(asteroid_info)
        
        return pd.DataFrame(asteroids_list)
    
    def _safe_float(self, value, default=0.0):
        """Safely convert to float"""
        try:
            return float(value) if value not in [None, '', 'null'] else default
        except:
            return default
    
    def _safe_int(self, value, default=0):
        """Safely convert to int"""
        try:
            return int(value) if value not in [None, '', 'null'] else default
        except:
            return default
    
    def calculate_impact_energy(self, diameter_m, velocity_km_s, density_kg_m3=3000):
        """
        Calculate kinetic energy of impact
        E = 0.5 * m * v^2
        """
        # Volume of sphere
        radius_m = diameter_m / 2
        volume_m3 = (4/3) * np.pi * radius_m**3
        
        # Mass
        mass_kg = volume_m3 * density_kg_m3
        
        # Kinetic energy
        velocity_m_s = velocity_km_s * 1000
        energy_joules = 0.5 * mass_kg * velocity_m_s**2
        
        # Convert to megatons TNT
        energy_megatons = energy_joules / 4.184e15
        
        return {
            'mass_kg': mass_kg,
            'mass_tons': mass_kg / 1000,
            'energy_joules': energy_joules,
            'energy_megatons': energy_megatons
        }
    
    def calculate_impact_probability(self, asteroid_data):
        """Simple impact probability estimation"""
        moid = asteroid_data.get('minimum_orbit_intersection', 0.05)
        uncertainty = asteroid_data.get('orbit_uncertainty', 5)
        
        if moid < 0.001:
            base_prob = 0.01
        elif moid < 0.01:
            base_prob = 0.001
        elif moid < 0.05:
            base_prob = 0.0001
        else:
            base_prob = 0.00001
        
        uncertainty_factor = 1 + (uncertainty / 9)
        probability = base_prob * uncertainty_factor
        
        return min(probability, 1.0)


# Test the collector
if __name__ == "__main__":
    print("="*60)
    print("NASA ASTEROID DATA COLLECTOR TEST")
    print("="*60)
    
    collector = EnhancedNASACollector()
    
    # Test 1: Get current asteroid feed
    print("\n--- Test 1: Current Asteroid Feed ---")
    asteroids = collector.get_asteroid_feed()
    
    if asteroids is not None:
        print(f"\n✓ Retrieved {len(asteroids)} asteroids")
        print(f"✓ Potentially hazardous: {asteroids['is_potentially_hazardous'].sum()}")
        
        # Save
        asteroids.to_csv('data/raw/nasa_asteroids_feed.csv', index=False)
        print("✓ Saved to: data/raw/nasa_asteroids_feed.csv")
        
        # Show sample
        print("\nSample data:")
        print(asteroids[['name', 'diameter_max_m', 'relative_velocity_km_s', 
                        'miss_distance_km', 'is_potentially_hazardous']].head())
    
    # Test 2: Look up famous asteroid (Apophis)
    print("\n--- Test 2: Lookup Apophis ---")
    apophis = collector.lookup_asteroid('99942')
    if apophis:
        print(f"✓ Name: {apophis['name']}")
        print(f"  Diameter: ~{apophis['estimated_diameter']['meters']['estimated_diameter_max']:.0f}m")
        print(f"  Hazardous: {apophis['is_potentially_hazardous_asteroid']}")
    
    # Test 3: Calculate impact energy
    print("\n--- Test 3: Impact Energy Calculation ---")
    if asteroids is not None and len(asteroids) > 0:
        test_asteroid = asteroids.iloc[0]
        diameter = (test_asteroid['diameter_min_m'] + test_asteroid['diameter_max_m']) / 2
        velocity = test_asteroid['relative_velocity_km_s']
        
        energy = collector.calculate_impact_energy(diameter, velocity)
        print(f"Asteroid: {test_asteroid['name']}")
        print(f"  Diameter: {diameter:.1f}m")
        print(f"  Velocity: {velocity:.1f} km/s")
        print(f"  Mass: {energy['mass_tons']:.0f} tons")
        print(f"  Energy: {energy['energy_megatons']:.6f} megatons TNT")
    
    print("\n" + "="*60)
    print("✓ ALL TESTS COMPLETE!")
    print("="*60)