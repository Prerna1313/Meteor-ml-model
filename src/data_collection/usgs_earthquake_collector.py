"""
USGS Earthquake Data Collector
NO API KEY REQUIRED - Free public API
Documentation: https://earthquake.usgs.gov/fdsnws/event/1/
"""

import requests
import pandas as pd
from datetime import datetime, timedelta
import json
import numpy as np

class USGSEarthquakeCollector:
    def __init__(self):
        """Initialize USGS API - No authentication needed!"""
        self.base_url = "https://earthquake.usgs.gov/fdsnws/event/1"
        self.query_url = f"{self.base_url}/query"
        self.count_url = f"{self.base_url}/count"
        self.version_url = f"{self.base_url}/version"
        
        print("✓ USGS Earthquake API initialized (No API key needed!)")
    
    def query_earthquakes(self, 
                         format='geojson',
                         starttime=None,
                         endtime=None,
                         minlatitude=None,
                         maxlatitude=None,
                         minlongitude=None,
                         maxlongitude=None,
                         latitude=None,
                         longitude=None,
                         maxradiuskm=None,
                         minmagnitude=None,
                         maxmagnitude=None,
                         mindepth=None,
                         maxdepth=None,
                         limit=None,
                         orderby='time'):
        """
        Query USGS earthquake database
        
        Parameters:
        -----------
        format : str - geojson, csv, xml
        starttime : str - YYYY-MM-DD
        endtime : str - YYYY-MM-DD
        minmagnitude : float - Minimum magnitude
        latitude, longitude : float - Center point for radius search
        maxradiuskm : float - Search radius in km
        minlatitude, maxlatitude, minlongitude, maxlongitude : float - Box search
        limit : int - Max results (default 20000)
        orderby : str - time, time-asc, magnitude, magnitude-asc
        """
        
        params = {
            'format': format,
            'orderby': orderby
        }
        
        # Add optional parameters
        if starttime:
            params['starttime'] = starttime
        if endtime:
            params['endtime'] = endtime
        if minlatitude is not None:
            params['minlatitude'] = minlatitude
        if maxlatitude is not None:
            params['maxlatitude'] = maxlatitude
        if minlongitude is not None:
            params['minlongitude'] = minlongitude
        if maxlongitude is not None:
            params['maxlongitude'] = maxlongitude
        if latitude is not None:
            params['latitude'] = latitude
        if longitude is not None:
            params['longitude'] = longitude
        if maxradiuskm is not None:
            params['maxradiuskm'] = maxradiuskm
        if minmagnitude is not None:
            params['minmagnitude'] = minmagnitude
        if maxmagnitude is not None:
            params['maxmagnitude'] = maxmagnitude
        if mindepth is not None:
            params['mindepth'] = mindepth
        if maxdepth is not None:
            params['maxdepth'] = maxdepth
        if limit:
            params['limit'] = limit
        
        print(f"Querying USGS earthquakes...")
        
        try:
            response = requests.get(self.query_url, params=params, timeout=30)
            
            if response.status_code == 200:
                if format == 'geojson':
                    data = response.json()
                    df = self.parse_geojson(data)
                    print(f"✓ Retrieved {len(df)} earthquakes")
                    return df
                else:
                    return response.text
            else:
                print(f"❌ Error {response.status_code}: {response.text[:200]}")
                return None
                
        except Exception as e:
            print(f"❌ Error: {e}")
            return None
    
    def count_earthquakes(self, **kwargs):
        """Count earthquakes without downloading full data"""
        kwargs.pop('format', None)
        
        try:
            response = requests.get(self.count_url, params=kwargs, timeout=10)
            
            if response.status_code == 200:
                count = int(response.text.strip())
                return count
            return None
            
        except Exception as e:
            print(f"Error counting: {e}")
            return None
    
    def parse_geojson(self, geojson_data):
        """Parse USGS GeoJSON into DataFrame"""
        earthquakes = []
        
        for feature in geojson_data['features']:
            props = feature['properties']
            coords = feature['geometry']['coordinates']
            
            earthquake = {
                'id': feature['id'],
                'time': pd.to_datetime(props['time'], unit='ms'),
                'latitude': coords[1],
                'longitude': coords[0],
                'depth_km': coords[2],
                'magnitude': props['mag'],
                'magnitude_type': props.get('magType', ''),
                'place': props['place'],
                'type': props['type'],
                'tsunami': props.get('tsunami', 0),
                'significance': props.get('sig', 0),
                'felt': props.get('felt', 0),
                'alert': props.get('alert', None),
                'url': props['url']
            }
            
            earthquakes.append(earthquake)
        
        df = pd.DataFrame(earthquakes)
        
        # Add energy calculations
        if len(df) > 0:
            df['energy_joules'] = 10**(1.5 * df['magnitude'] + 4.8)
            df['energy_megatons'] = df['energy_joules'] / 4.184e15
        
        return df
    
    def get_recent_earthquakes(self, days=30, minmagnitude=4.5):
        """Get recent earthquakes"""
        starttime = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
        
        return self.query_earthquakes(
            starttime=starttime,
            minmagnitude=minmagnitude,
            orderby='magnitude'
        )
    
    def get_significant_earthquakes(self, days_back=365):
        """Get significant earthquakes (M6+)"""
        starttime = (datetime.now() - timedelta(days=days_back)).strftime('%Y-%m-%d')
        
        return self.query_earthquakes(
            starttime=starttime,
            minmagnitude=6.0,
            orderby='magnitude'
        )
    
    def simulate_impact_earthquake(self, impact_lat, impact_lon, energy_megatons):
        """
        Simulate earthquake from asteroid impact
        """
        # Energy to magnitude conversion
        magnitude = 0.67 * np.log10(energy_megatons + 0.001) + 5.87
        magnitude = min(magnitude, 9.5)
        
        # Affected area
        affected_area_km2 = 10**(magnitude - 4)
        
        # Shaking at different distances
        distances_km = [0, 10, 50, 100, 200, 500]
        intensities = []
        
        for distance in distances_km:
            if distance == 0:
                intensity = magnitude
            else:
                intensity = magnitude - 3 * np.log10(distance/10) - 0.006 * distance
                intensity = max(0, intensity)
            intensities.append(intensity)
        
        return {
            'equivalent_magnitude': round(magnitude, 1),
            'affected_area_km2': round(affected_area_km2, 0),
            'shaking_zones': dict(zip(distances_km, intensities)),
            'expected_aftershocks': int(10**(magnitude - 4)),
            'duration_seconds': int(10 + magnitude * 5)
        }


# Test the collector
if __name__ == "__main__":
    print("="*60)
    print("USGS EARTHQUAKE DATA COLLECTOR TEST")
    print("="*60)
    
    collector = USGSEarthquakeCollector()
    
    # Test 1: Recent earthquakes
    print("\n--- Test 1: Recent Earthquakes (M5.0+) ---")
    recent = collector.get_recent_earthquakes(days=30, minmagnitude=5.0)
    
    if recent is not None:
        print(f"✓ Found {len(recent)} earthquakes")
        
        # Save
        recent.to_csv('data/raw/usgs_earthquakes.csv', index=False)
        print("✓ Saved to: data/raw/usgs_earthquakes.csv")
        
        # Show top 5
        print("\nTop 5 by magnitude:")
        print(recent.nlargest(5, 'magnitude')[['time', 'magnitude', 'place', 'depth_km']])
    
    # Test 2: Count earthquakes
    print("\n--- Test 2: Count This Week ---")
    count = collector.count_earthquakes(
        starttime=(datetime.now() - timedelta(days=7)).strftime('%Y-%m-%d'),
        minmagnitude=4.0
    )
    print(f"Earthquakes M4.0+ this week: {count}")
    
    # Test 3: Simulate impact
    print("\n--- Test 3: Simulated Impact Earthquake ---")
    impact = collector.simulate_impact_earthquake(40.7128, -74.0060, 10)
    print(f"10 MT impact would cause:")
    print(f"  Magnitude: M{impact['equivalent_magnitude']}")
    print(f"  Affected area: {impact['affected_area_km2']:,} km²")
    
    print("\n" + "="*60)
    print("✓ ALL TESTS COMPLETE!")
    print("="*60)