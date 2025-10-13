"""
Unified Prediction System
Loads and uses trained ML models for asteroid impact predictions
"""

import pandas as pd
import numpy as np
import pickle
import json
from datetime import datetime
import sys
import os
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_collection.enhanced_nasa_collector import EnhancedNASACollector

import tensorflow as tf
import warnings
warnings.filterwarnings('ignore')

class UnifiedPredictor:
    def __init__(self, models_dir=None):
        """
        Load trained models and prepare for predictions
        
        Parameters:
        -----------
        models_dir : str or Path, optional
            Directory containing trained models
        """
        # Determine models directory
        if models_dir is None:
            # Assume we're in src/ml_models/, so go up to project root
            project_root = Path(__file__).parent.parent.parent
            self.models_dir = project_root / 'models'
        else:
            self.models_dir = Path(models_dir)
        
        self.models = {}
        self.scalers = None
        self.feature_columns = None
        self.nasa_collector = EnhancedNASACollector()
        
        # Load models
        self.load_models()
    
    def load_models(self):
        """Load all trained models and metadata"""
        print("Loading trained models...")
        
        # Check if models directory exists
        if not self.models_dir.exists():
            print(f"⚠️  Models directory not found: {self.models_dir}")
            print("   Please train models first:")
            print("   python src/ml_models/integrated_ml_trainer.py")
            return
        
        try:
            # Load scalers
            scalers_path = self.models_dir / 'scalers.pkl'
            if scalers_path.exists():
                with open(scalers_path, 'rb') as f:
                    self.scalers = pickle.load(f)
                print("✓ Scalers loaded")
            else:
                print("✗ scalers.pkl not found")
                return
            
            # Load feature columns
            features_path = self.models_dir / 'feature_columns.json'
            if features_path.exists():
                with open(features_path, 'r') as f:
                    self.feature_columns = json.load(f)
                print(f"✓ {len(self.feature_columns)} feature columns loaded")
            else:
                print("✗ feature_columns.json not found")
                return
            
            # Load models for each target
            targets = ['damage_radius_km', 'earthquake_magnitude', 'crater_diameter_km']
            model_types = ['ridge', 'rf', 'gb', 'nn']
            
            models_loaded = 0
            for target in targets:
                for model_type in model_types:
                    try:
                        if model_type == 'nn':
                            # Load Keras/TensorFlow model (try .keras first, then .h5)
                            model_path_keras = self.models_dir / f'{target}_nn.keras'
                            model_path_h5 = self.models_dir / f'{target}_nn.h5'
                            
                            if model_path_keras.exists():
                                model = tf.keras.models.load_model(model_path_keras)
                                self.models[f'{target}_{model_type}'] = model
                                models_loaded += 1

                            elif model_path_h5.exists():
                                model = tf.keras.models.load_model(model_path_h5)
                                self.models[f'{target}_{model_type}'] = model
                                models_loaded += 1
                                
                    except Exception as e:
                        print(f"  ⚠️  Could not load {target}_{model_type}: {e}")
            
            print(f"✓ Loaded {models_loaded} models")
            
        except Exception as e:
            print(f"❌ Error loading models: {e}")
    
    def predict_from_parameters(self, diameter_m, velocity_km_s, 
                                distance_km=0, angle_deg=45,
                                eccentricity=0.2, inclination=5.0):
        """
        Make impact predictions from asteroid parameters
        
        Parameters:
        -----------
        diameter_m : float
            Asteroid diameter in meters
        velocity_km_s : float
            Impact velocity in km/s
        distance_km : float, optional
            Miss distance in km (0 for impact)
        angle_deg : float, optional
            Impact angle in degrees
        eccentricity : float, optional
            Orbital eccentricity
        inclination : float, optional
            Orbital inclination
        
        Returns:
        --------
        dict : Predictions including damage radius, earthquake magnitude, etc.
        """
        
        if not self.models or not self.scalers or not self.feature_columns:
            raise RuntimeError("Models not loaded. Please train models first.")
        
        # Create feature vector
        features = self._create_features(
            diameter_m, velocity_km_s, distance_km,
            eccentricity, inclination
        )
        
        # Make predictions
        predictions = self._make_predictions(features)
        
        return predictions
    
    def _create_features(self, diameter_m, velocity_km_s, distance_km, 
                        eccentricity, inclination):
        """Create feature vector from parameters"""
        
        # Calculate impact energy
        impact_calc = self.nasa_collector.calculate_impact_energy(
            diameter_m, velocity_km_s
        )
        
        # Create feature dictionary
        features = {
            'diameter_m': diameter_m,
            'diameter_min_m': diameter_m * 0.9,
            'diameter_max_m': diameter_m * 1.1,
            'diameter_uncertainty': diameter_m * 0.2,
            'velocity_km_s': velocity_km_s,
            'velocity_km_h': velocity_km_s * 3600,
            'mass_kg': impact_calc['mass_kg'],
            'kinetic_energy_joules': impact_calc['energy_joules'],
            'energy_megatons': impact_calc['energy_megatons'],
            'miss_distance_km': distance_km,
            'miss_distance_lunar': distance_km / 384400,
            'miss_distance_au': distance_km / 1.496e8,
            'eccentricity': eccentricity,
            'semi_major_axis_au': 1.0,
            'inclination_deg': inclination,
            'perihelion_au': 1.0 * (1 - eccentricity),
            'aphelion_au': 1.0 * (1 + eccentricity),
            'is_hazardous': 1,
            'absolute_magnitude': 25 - 2.5 * np.log10(diameter_m/1000 + 0.001),
            'moid_au': 0,
            'orbit_uncertainty': 5,
            'log_energy': np.log10(impact_calc['energy_megatons'] + 1e-10),
            'log_distance': np.log10(distance_km + 1),
            'velocity_squared': velocity_km_s ** 2,
            'momentum': impact_calc['mass_kg'] * velocity_km_s * 1000
        }
        
        return pd.Series(features)
    
    def _make_predictions(self, features):
        """Make predictions using ensemble of models"""
        
        # Prepare feature vector
        X = pd.DataFrame([features])
        
        # Ensure all required features are present
        missing_features = set(self.feature_columns) - set(X.columns)
        for feat in missing_features:
            X[feat] = 0
        
        # Reorder to match training
        X = X[self.feature_columns]
        
        # Scale features
        X_scaled = self.scalers['features'].transform(X)
        
        predictions = {}
        
        # Make predictions for each target
        targets = ['damage_radius_km', 'earthquake_magnitude', 'crater_diameter_km']
        
        for target in targets:
            target_predictions = []
            
            # Get predictions from all available models
            for model_type in ['ridge', 'rf', 'gb', 'nn']:
                model_key = f'{target}_{model_type}'
                
                if model_key in self.models:
                    model = self.models[model_key]
                    
                    try:
                        if model_type == 'nn':
                            # Neural network prediction
                            pred = model.predict(X_scaled, verbose=0)
                            if pred.ndim > 1:
                                pred = pred[0][0]
                            else:
                                pred = pred[0]
                        else:
                            # Scikit-learn prediction
                            pred = model.predict(X_scaled)[0]
                        
                        target_predictions.append(float(pred))
                    except Exception as e:
                        print(f"Warning: Prediction failed for {model_key}: {e}")
            
            # Ensemble: average of all models
            if target_predictions:
                predictions[target] = np.mean(target_predictions)
                predictions[f'{target}_std'] = np.std(target_predictions)
                predictions[f'{target}_min'] = np.min(target_predictions)
                predictions[f'{target}_max'] = np.max(target_predictions)
            else:
                # Fallback if no predictions available
                predictions[target] = 0.0
                predictions[f'{target}_std'] = 0.0
        
        # Add derived metrics
        predictions['affected_area_km2'] = np.pi * predictions['damage_radius_km']**2
        predictions['evacuation_zone_km'] = predictions['damage_radius_km'] * 2
        predictions['mercalli_intensity'] = self._magnitude_to_mercalli(
            predictions['earthquake_magnitude']
        )
        predictions['confidence_score'] = self._calculate_confidence(predictions)
        
        return predictions
    
    def _magnitude_to_mercalli(self, magnitude):
        """Convert earthquake magnitude to Mercalli intensity"""
        if magnitude < 3.0:
            return "I - Not felt"
        elif magnitude < 3.9:
            return "II-III - Weak"
        elif magnitude < 4.9:
            return "IV-V - Light to Moderate"
        elif magnitude < 5.9:
            return "VI-VII - Strong"
        elif magnitude < 6.9:
            return "VIII-IX - Very Strong"
        else:
            return "X-XII - Extreme Destruction"
    
    def _calculate_confidence(self, predictions):
        """Calculate confidence score based on prediction variance"""
        stds = []
        for key in predictions:
            if '_std' in key:
                stds.append(predictions[key])
        
        if stds and np.mean(stds) > 0:
            avg_std = np.mean(stds)
            # Lower variance = higher confidence
            confidence = max(0, min(100, 100 - avg_std * 10))
            return round(confidence, 1)
        
        return 75.0  # Default confidence
    
    def generate_impact_report(self, predictions, input_params):
        """Generate detailed impact assessment report"""
        
        report = f"""
{'='*70}
          ASTEROID IMPACT ASSESSMENT REPORT
{'='*70}

ASTEROID PARAMETERS:
--------------------
Diameter: {input_params.get('diameter_m', 'N/A')} meters
Velocity: {input_params.get('velocity_km_s', 'N/A')} km/s
Impact Angle: {input_params.get('angle_deg', 45)}°

{'='*70}
PREDICTED IMPACT EFFECTS (ML Models)
{'='*70}

DAMAGE RADIUS: {predictions['damage_radius_km']:.2f} km
  • Uncertainty: ±{predictions.get('damage_radius_km_std', 0):.2f} km
  • Range: {predictions.get('damage_radius_km_min', 0):.2f} - {predictions.get('damage_radius_km_max', 0):.2f} km
  • Affected Area: {predictions['affected_area_km2']:,.0f} km²
  • Evacuation Zone: {predictions['evacuation_zone_km']:.0f} km radius

EARTHQUAKE MAGNITUDE: {predictions['earthquake_magnitude']:.1f}
  • Mercalli Intensity: {predictions['mercalli_intensity']}
  • Uncertainty: ±{predictions.get('earthquake_magnitude_std', 0):.2f}

CRATER DIAMETER: {predictions['crater_diameter_km']:.2f} km
  • Uncertainty: ±{predictions.get('crater_diameter_km_std', 0):.2f} km

CONFIDENCE SCORE: {predictions['confidence_score']:.1f}%

{'='*70}
IMPACT SEVERITY ASSESSMENT
{'='*70}
"""
        
        damage_radius = predictions['damage_radius_km']
        
        if damage_radius > 100:
            severity = "CATASTROPHIC"
            description = "⚠️⚠️⚠️ EXTINCTION-LEVEL EVENT"
        elif damage_radius > 50:
            severity = "EXTREME"
            description = "⚠️⚠️ CONTINENTAL-SCALE DISASTER"
        elif damage_radius > 20:
            severity = "SEVERE"
            description = "⚠️ MAJOR REGIONAL IMPACT"
        elif damage_radius > 5:
            severity = "MODERATE"
            description = "⚠️ SIGNIFICANT LOCAL IMPACT"
        else:
            severity = "MINOR"
            description = "LIMITED LOCAL EFFECTS"
        
        report += f"\nSeverity: {severity}\n{description}\n"
        
        report += f"""
{'='*70}
Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Prediction System: ML Ensemble (Gradient Boosting, Random Forest, Ridge, NN)
{'='*70}
"""
        
        return report


# Test the predictor
if __name__ == "__main__":
    print("="*70)
    print("UNIFIED PREDICTOR TEST")
    print("="*70)
    
    try:
        predictor = UnifiedPredictor()
        
        if len(predictor.models) == 0:
            print("\n❌ No models loaded!")
            print("Please train models first:")
            print("  python src/ml_models/integrated_ml_trainer.py")
        else:
            print(f"\n✓ {len(predictor.models)} models loaded successfully")
            
            # Test predictions
            test_cases = [
                {
                    'name': 'Small (Chelyabinsk-like)',
                    'diameter_m': 20,
                    'velocity_km_s': 19,
                    'angle_deg': 18
                },
                {
                    'name': 'Medium (Tunguska-like)',
                    'diameter_m': 60,
                    'velocity_km_s': 30,
                    'angle_deg': 45
                },
                {
                    'name': 'Large (City-killer)',
                    'diameter_m': 200,
                    'velocity_km_s': 25,
                    'angle_deg': 60
                }
            ]
            
            for test in test_cases:
                print(f"\n{'='*70}")
                print(f"TEST: {test['name']}")
                print(f"{'='*70}")
                
                predictions = predictor.predict_from_parameters(
                    diameter_m=test['diameter_m'],
                    velocity_km_s=test['velocity_km_s'],
                    angle_deg=test['angle_deg']
                )
                
                report = predictor.generate_impact_report(predictions, test)
                print(report)
            
            print("\n" + "="*70)
            print("✓ ALL TESTS COMPLETE!")
            print("="*70)
            
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()