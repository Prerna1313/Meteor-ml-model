"""
Master Data Integration Pipeline
Connects APIs to ML models
"""

import pandas as pd
import numpy as np
import sys
import os
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_collection.enhanced_nasa_collector import EnhancedNASACollector
from data_collection.usgs_earthquake_collector import USGSEarthquakeCollector

class DataIntegrationPipeline:
    def __init__(self):
        """Initialize all data collectors"""
        self.nasa_collector = EnhancedNASACollector()
        self.usgs_collector = USGSEarthquakeCollector()
        
        self.asteroid_data = None
        self.earthquake_data = None
        self.integrated_dataset = None
    
    def collect_all_data(self, days_ahead=30):
        """Collect data from all APIs"""
        print("="*60)
        print("COLLECTING DATA FROM ALL APIs")
        print("="*60)
        
        # 1. NASA asteroids
        print("\n1. Fetching NASA asteroid data...")
        self.asteroid_data = self.nasa_collector.get_asteroid_feed_extended(days=days_ahead)
        
        if self.asteroid_data is not None:
            print(f"✓ Collected {len(self.asteroid_data)} asteroids")
            self.asteroid_data.to_csv('data/raw/asteroids_latest.csv', index=False)
        
        # 2. USGS earthquakes
        print("\n2. Fetching USGS earthquake data...")
        self.earthquake_data = self.usgs_collector.get_significant_earthquakes(days_back=365)
        
        if self.earthquake_data is not None:
            print(f"✓ Collected {len(self.earthquake_data)} earthquakes")
            self.earthquake_data.to_csv('data/raw/earthquakes_latest.csv', index=False)
        
        return self.asteroid_data, self.earthquake_data
    
    def engineer_features(self, asteroid_df):
        """Create ML features from raw asteroid data"""
        print("\n" + "="*60)
        print("ENGINEERING FEATURES FOR ML")
        print("="*60)
        
        features_list = []
        
        for idx, asteroid in asteroid_df.iterrows():
            try:
                # Calculate averages
                diameter_avg = (asteroid['diameter_min_m'] + asteroid['diameter_max_m']) / 2
                
                # Calculate impact energy
                impact_calc = self.nasa_collector.calculate_impact_energy(
                    diameter_avg,
                    asteroid['relative_velocity_km_s']
                )
                
                # Create features
                features = {
                    # Physical
                    'diameter_m': diameter_avg,
                    'diameter_min_m': asteroid['diameter_min_m'],
                    'diameter_max_m': asteroid['diameter_max_m'],
                    'diameter_uncertainty': asteroid['diameter_max_m'] - asteroid['diameter_min_m'],
                    
                    # Kinematic
                    'velocity_km_s': asteroid['relative_velocity_km_s'],
                    'velocity_km_h': asteroid['relative_velocity_km_h'],
                    
                    # Energy
                    'mass_kg': impact_calc['mass_kg'],
                    'kinetic_energy_joules': impact_calc['energy_joules'],
                    'energy_megatons': impact_calc['energy_megatons'],
                    
                    # Orbital
                    'miss_distance_km': asteroid['miss_distance_km'],
                    'miss_distance_lunar': asteroid['miss_distance_lunar'],
                    'miss_distance_au': asteroid['miss_distance_astronomical'],
                    'eccentricity': asteroid['eccentricity'],
                    'semi_major_axis_au': asteroid['semi_major_axis'],
                    'inclination_deg': asteroid['inclination'],
                    'perihelion_au': asteroid['perihelion_distance'],
                    'aphelion_au': asteroid['aphelion_distance'],
                    
                    # Risk
                    'is_hazardous': int(asteroid['is_potentially_hazardous']),
                    'absolute_magnitude': asteroid['absolute_magnitude_h'],
                    'moid_au': asteroid['minimum_orbit_intersection'],
                    'orbit_uncertainty': asteroid['orbit_uncertainty'],
                    
                    # Derived
                    'log_energy': np.log10(impact_calc['energy_megatons'] + 1e-10),
                    'log_distance': np.log10(asteroid['miss_distance_km'] + 1),
                    'velocity_squared': asteroid['relative_velocity_km_s'] ** 2,
                    'momentum': impact_calc['mass_kg'] * asteroid['relative_velocity_km_s'] * 1000,
                    
                    # Targets (what we predict)
                    'damage_radius_km': self.estimate_damage_radius(impact_calc['energy_megatons']),
                    'earthquake_magnitude': self.estimate_earthquake_magnitude(impact_calc['energy_megatons']),
                    'crater_diameter_km': self.estimate_crater_size(diameter_avg, asteroid['relative_velocity_km_s']),
                    
                    # Metadata
                    'asteroid_id': asteroid['id'],
                    'asteroid_name': asteroid['name'],
                    'observation_date': asteroid['close_approach_date']
                }
                
                features_list.append(features)
                
            except Exception as e:
                print(f"Error processing {asteroid.get('name', 'unknown')}: {e}")
                continue
        
        features_df = pd.DataFrame(features_list)
        print(f"\n✓ Created {len(features_df)} feature vectors")
        print(f"✓ Features per sample: {len(features_df.columns)}")
        
        features_df.to_csv('data/processed/ml_features.csv', index=False)
        
        return features_df
    
    def estimate_damage_radius(self, energy_mt):
        """Estimate damage radius from energy"""
        return 2 * (energy_mt ** 0.33)
    
    def estimate_earthquake_magnitude(self, energy_mt):
        """Convert energy to earthquake magnitude"""
        if energy_mt > 0:
            magnitude = 4.0 + 0.67 * np.log10(energy_mt)
            return min(magnitude, 9.5)
        return 0
    
    def estimate_crater_size(self, diameter_m, velocity_km_s):
        """Estimate crater diameter"""
        energy_factor = (diameter_m * velocity_km_s) ** 0.3
        return energy_factor * 0.1
    
    def generate_synthetic_impacts(self, n_samples=1000):
        """Generate synthetic training data"""
        print("\nGenerating synthetic impact scenarios...")
        
        synthetic_data = []
        
        for i in range(n_samples):
            diameter = np.random.lognormal(3.0, 1.0)
            diameter = np.clip(diameter, 1, 500)
            
            velocity = np.random.uniform(11, 72)
            
            mass = 3000 * (4/3) * np.pi * (diameter/2)**3
            energy_j = 0.5 * mass * (velocity * 1000)**2
            energy_mt = energy_j / 4.184e15
            
            sample = {
                'diameter_m': diameter,
                'diameter_min_m': diameter * 0.8,
                'diameter_max_m': diameter * 1.2,
                'diameter_uncertainty': diameter * 0.4,
                'velocity_km_s': velocity,
                'velocity_km_h': velocity * 3600,
                'mass_kg': mass,
                'kinetic_energy_joules': energy_j,
                'energy_megatons': energy_mt,
                'miss_distance_km': 0,
                'miss_distance_lunar': 0,
                'miss_distance_au': 0,
                'eccentricity': np.random.uniform(0, 0.9),
                'semi_major_axis_au': np.random.uniform(0.5, 3),
                'inclination_deg': np.random.uniform(0, 30),
                'perihelion_au': np.random.uniform(0.3, 1),
                'aphelion_au': np.random.uniform(1, 4),
                'is_hazardous': 1,
                'absolute_magnitude': 25 - 2.5 * np.log10(diameter/1000),
                'moid_au': 0,
                'orbit_uncertainty': np.random.randint(0, 9),
                'log_energy': np.log10(energy_mt + 1e-10),
                'log_distance': 0,
                'velocity_squared': velocity ** 2,
                'momentum': mass * velocity * 1000,
                'damage_radius_km': self.estimate_damage_radius(energy_mt),
                'earthquake_magnitude': self.estimate_earthquake_magnitude(energy_mt),
                'crater_diameter_km': self.estimate_crater_size(diameter, velocity),
                'asteroid_id': f'SYNTHETIC_{i}',
                'asteroid_name': f'Synthetic_{i}',
                'observation_date': datetime.now().strftime('%Y-%m-%d')
            }
            
            synthetic_data.append(sample)
        
        print(f"✓ Generated {len(synthetic_data)} synthetic samples")
        return pd.DataFrame(synthetic_data)
    
    def create_training_dataset(self):
        """Create complete ML training dataset"""
        print("\n" + "="*60)
        print("CREATING INTEGRATED ML DATASET")
        print("="*60)
        
        # Collect data if not already done
        if self.asteroid_data is None:
            self.collect_all_data()
        
        # Engineer features
        ml_features = self.engineer_features(self.asteroid_data)
        
        # Generate synthetic data
        synthetic = self.generate_synthetic_impacts(1000)
        
        # Combine
        self.integrated_dataset = pd.concat([ml_features, synthetic], ignore_index=True)
        
        print(f"\n✓ Created dataset with {len(self.integrated_dataset)} samples")
        
        # Save
        self.integrated_dataset.to_csv('data/processed/integrated_ml_dataset.csv', index=False)
        
        return self.integrated_dataset


# Run the pipeline
if __name__ == "__main__":
    pipeline = DataIntegrationPipeline()
    
    # Collect all data
    asteroids, earthquakes = pipeline.collect_all_data(days_ahead=30)
    
    # Create ML dataset
    ml_dataset = pipeline.create_training_dataset()
    
    print("\n" + "="*60)
    print("✓ DATA INTEGRATION COMPLETE!")
    print("="*60)
    print(f"\nDataset shape: {ml_dataset.shape}")
    print(f"Saved to: data/processed/integrated_ml_dataset.csv")