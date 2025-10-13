"""
Trajectory API - Real-time asteroid path calculation
PRODUCTION VERSION - All functions implemented
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict
import sys
import os
from datetime import datetime, timedelta
import logging

# Add project path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Try imports with error handling
try:
    from ml_models.orbital_mechanics import OrbitalMechanics
    logger.info("✓ Imported OrbitalMechanics")
except ImportError as e:
    logger.error(f"Failed to import OrbitalMechanics: {e}")
    OrbitalMechanics = None

try:
    from ml_models.unified_predictor import UnifiedPredictor
    logger.info("✓ Imported UnifiedPredictor")
except ImportError as e:
    logger.error(f"Failed to import UnifiedPredictor: {e}")
    UnifiedPredictor = None

try:
    from data_collection.enhanced_nasa_collector import EnhancedNASACollector
    logger.info("✓ Imported EnhancedNASACollector")
except ImportError as e:
    logger.error(f"Failed to import EnhancedNASACollector: {e}")
    EnhancedNASACollector = None

# FastAPI app
app = FastAPI(
    title="Asteroid Trajectory Simulation API",
    description="Real-time asteroid trajectory calculation with ML predictions",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components (with error handling)
orbital_calc = OrbitalMechanics() if OrbitalMechanics else None
predictor = UnifiedPredictor() if UnifiedPredictor else None
nasa_collector = EnhancedNASACollector() if EnhancedNASACollector else None

# Pydantic models
class TrajectoryPoint(BaseModel):
    time: str
    x: float
    y: float
    z: float
    distance_from_earth_km: float
    velocity_km_s: float

class ClosestApproach(BaseModel):
    date: str
    distance_km: float
    distance_lunar: float
    velocity_km_s: float
    is_impact: bool

class OrbitalElements(BaseModel):
    semi_major_axis: float
    eccentricity: float
    inclination: float
    ascending_node_longitude: float
    perihelion_argument: float
    mean_anomaly: float
    orbital_period: float

class TrajectoryResponse(BaseModel):
    asteroid_id: str
    asteroid_name: str
    diameter_m: float
    is_hazardous: bool
    trajectory_points: List[TrajectoryPoint]
    closest_approach: ClosestApproach
    impact_prediction: Optional[Dict] = None
    orbital_elements: OrbitalElements

@app.get("/")
def root():
    """API information and health check"""
    components_status = {
        "orbital_mechanics": orbital_calc is not None,
        "ml_predictor": predictor is not None,
        "nasa_collector": nasa_collector is not None
    }
    
    return {
        "service": "Asteroid Trajectory Simulation API",
        "version": "1.0.0",
        "status": "operational" if all(components_status.values()) else "degraded",
        "components": components_status,
        "endpoints": {
            "GET /": "API information",
            "GET /health": "Health check",
            "GET /live-asteroids": "Get current asteroids with trajectories",
            "GET /trajectory/{asteroid_id}": "Get specific asteroid trajectory",
            "POST /simulate-approach": "Simulate asteroid approach"
        }
    }

@app.get("/health")
def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "components": {
            "orbital_calculator": orbital_calc is not None,
            "ml_predictor": predictor is not None and len(predictor.models) > 0,
            "nasa_api": nasa_collector is not None
        }
    }

@app.get("/live-asteroids")
async def get_live_asteroids_with_trajectories(limit: int = 10):
    """
    Get current near-Earth asteroids with trajectory data
    
    Parameters:
    - limit: Maximum number of asteroids to return (default: 10)
    """
    if not nasa_collector:
        raise HTTPException(status_code=503, detail="NASA collector not available")
    if not orbital_calc:
        raise HTTPException(status_code=503, detail="Orbital calculator not available")
    
    try:
        logger.info(f"Fetching live asteroids (limit: {limit})")
        
        # Fetch from NASA
        asteroids_df = nasa_collector.get_asteroid_feed()
        
        if asteroids_df is None or len(asteroids_df) == 0:
            logger.warning("No asteroids found from NASA API")
            return {
                "count": 0,
                "asteroids": [],
                "timestamp": datetime.now().isoformat(),
                "message": "No asteroids currently approaching Earth"
            }
        
        results = []
        errors = []
        
        # Process asteroids
        for idx, asteroid in asteroids_df.head(limit).iterrows():
            try:
                trajectory_data = calculate_trajectory_from_asteroid(asteroid)
                if trajectory_data:
                    results.append(trajectory_data)
                else:
                    errors.append(asteroid.get('name', 'unknown'))
            except Exception as e:
                logger.error(f"Error processing asteroid {asteroid.get('name', 'unknown')}: {e}")
                errors.append(asteroid.get('name', 'unknown'))
                continue
        
        response = {
            "count": len(results),
            "asteroids": results,
            "timestamp": datetime.now().isoformat()
        }
        
        if errors:
            response["errors"] = {
                "count": len(errors),
                "failed_asteroids": errors
            }
        
        logger.info(f"Successfully processed {len(results)} asteroids")
        return response
        
    except Exception as e:
        logger.error(f"Error in get_live_asteroids: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch asteroids: {str(e)}")

@app.get("/trajectory/{asteroid_id}")
async def get_asteroid_trajectory(asteroid_id: str, days: int = 30):
    """
    Get detailed trajectory for specific asteroid
    
    Parameters:
    - asteroid_id: NASA JPL asteroid ID
    - days: Number of days to calculate trajectory (default: 30)
    """
    if not nasa_collector:
        raise HTTPException(status_code=503, detail="NASA collector not available")
    if not orbital_calc:
        raise HTTPException(status_code=503, detail="Orbital calculator not available")
    
    try:
        logger.info(f"Looking up asteroid {asteroid_id}")
        
        # Look up asteroid
        asteroid_data = nasa_collector.lookup_asteroid(asteroid_id)
        
        if not asteroid_data:
            raise HTTPException(
                status_code=404, 
                detail=f"Asteroid {asteroid_id} not found in NASA database"
            )
        
        # Calculate detailed trajectory
        trajectory = calculate_detailed_trajectory(asteroid_data, days)
        
        return trajectory
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting trajectory for {asteroid_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Trajectory calculation failed: {str(e)}")

@app.post("/simulate-approach")
async def simulate_asteroid_approach(
    diameter_m: float,
    velocity_km_s: float,
    distance_km: float,
    days_to_impact: int = 30,
    angle_deg: float = 45
):
    """
    Simulate a hypothetical asteroid approach
    
    Parameters:
    - diameter_m: Asteroid diameter in meters
    - velocity_km_s: Impact velocity in km/s
    - distance_km: Initial distance in kilometers
    - days_to_impact: Days until closest approach (default: 30)
    - angle_deg: Impact angle in degrees (default: 45)
    
    Returns trajectory points and ML predictions
    """
    if not orbital_calc:
        raise HTTPException(status_code=503, detail="Orbital calculator not available")
    
    # Validate inputs
    if diameter_m <= 0 or diameter_m > 10000:
        raise HTTPException(status_code=400, detail="Diameter must be between 0 and 10000 meters")
    if velocity_km_s < 11 or velocity_km_s > 72:
        raise HTTPException(status_code=400, detail="Velocity must be between 11 and 72 km/s")
    if days_to_impact < 1 or days_to_impact > 365:
        raise HTTPException(status_code=400, detail="Days must be between 1 and 365")
    
    try:
        logger.info(f"Simulating approach: {diameter_m}m at {velocity_km_s}km/s, {distance_km}km away")
        
        # Create synthetic orbital elements
        orbital_elements = create_synthetic_orbit(distance_km, velocity_km_s, days_to_impact)
        
        # Calculate trajectory
        start_date = datetime.now()
        end_date = start_date + timedelta(days=days_to_impact)
        
        trajectory_df = orbital_calc.propagate_orbit(
            orbital_elements,
            start_date,
            end_date,
            time_step_days=0.1  # 2.4 hour intervals
        )
        
        # Convert to API format
        trajectory_points = []
        for idx, row in trajectory_df.iterrows():
            trajectory_points.append({
                "time": row['date'].isoformat(),
                "x": float(row['x_au']),
                "y": float(row['y_au']),
                "z": float(row['z_au']),
                "distance_from_earth_km": float(row['distance_from_earth_km']),
                "velocity_km_s": float(row['speed_km_s'])
            })
        
        # Find closest approach
        closest = orbital_calc.calculate_close_approach(trajectory_df)
        
        # ML Predictions
        predictions = None
        if predictor:
            try:
                predictions = predictor.predict_from_parameters(
                    diameter_m=diameter_m,
                    velocity_km_s=velocity_km_s,
                    angle_deg=angle_deg,
                    distance_km=closest['distance_km']
                )
                logger.info("ML predictions generated successfully")
            except Exception as e:
                logger.warning(f"ML prediction failed: {e}")
                predictions = {"error": "Prediction unavailable", "message": str(e)}
        
        return {
            "trajectory_points": trajectory_points,
            "closest_approach": {
                "date": closest['date'].isoformat(),
                "distance_km": float(closest['distance_km']),
                "distance_lunar": float(closest['distance_lunar']),
                "velocity_km_s": float(closest['speed_km_s']),
                "is_impact": bool(closest['is_impact'])
            },
            "impact_prediction": predictions,
            "simulation_params": {
                "diameter_m": diameter_m,
                "velocity_km_s": velocity_km_s,
                "angle_deg": angle_deg,
                "initial_distance_km": distance_km,
                "days_to_approach": days_to_impact
            },
            "orbital_elements": orbital_elements
        }
        
    except Exception as e:
        logger.error(f"Simulation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Simulation failed: {str(e)}")

# Helper functions

def calculate_trajectory_from_asteroid(asteroid_row):
    """
    Calculate trajectory from NASA asteroid data
    Returns None if calculation fails
    """
    try:
        asteroid_name = str(asteroid_row.get('name', 'Unknown'))
        
        # Safely extract orbital elements with better defaults
        def safe_float(value, default=0.0):
            """Safely convert to float"""
            try:
                if pd.isna(value) or value == '' or value == 'null':
                    return default
                return float(value)
            except:
                return default
        
        # Extract with validation
        semi_major_axis = safe_float(asteroid_row.get('semi_major_axis'), 1.0)
        eccentricity = safe_float(asteroid_row.get('eccentricity'), 0.2)
        inclination = safe_float(asteroid_row.get('inclination'), 5.0)
        
        # Validate orbital elements
        if semi_major_axis <= 0 or semi_major_axis > 10:
            logger.warning(f"Invalid semi-major axis for {asteroid_name}: {semi_major_axis}")
            semi_major_axis = 1.0
        
        if eccentricity < 0 or eccentricity >= 1:
            logger.warning(f"Invalid eccentricity for {asteroid_name}: {eccentricity}")
            eccentricity = 0.2
        
        orbital_elements = {
            'semi_major_axis': semi_major_axis,
            'eccentricity': eccentricity,
            'inclination': inclination,
            'ascending_node_longitude': safe_float(asteroid_row.get('ascending_node_longitude'), 0.0),
            'perihelion_argument': safe_float(asteroid_row.get('perihelion_argument'), 0.0),
            'mean_anomaly': safe_float(asteroid_row.get('mean_anomaly'), 0.0),
            'orbital_period': safe_float(asteroid_row.get('orbital_period'), 365.25)
        }
        
        # Validate orbital period
        if orbital_elements['orbital_period'] <= 0:
            # Calculate from Kepler's 3rd law: T^2 = a^3
            orbital_elements['orbital_period'] = 365.25 * (semi_major_axis ** 1.5)
        
        logger.info(f"Processing {asteroid_name} with a={semi_major_axis:.3f} AU, e={eccentricity:.3f}")
        
        # Calculate 30-day trajectory
        start_date = datetime.now()
        end_date = start_date + timedelta(days=30)
        
        # Use try-catch for trajectory calculation
        try:
            trajectory_df = orbital_calc.propagate_orbit(
                orbital_elements,
                start_date,
                end_date,
                time_step_days=1.0  # Use daily instead of 0.5 for speed
            )
        except Exception as traj_error:
            logger.error(f"Trajectory calculation failed for {asteroid_name}: {traj_error}")
            return None
        
        if trajectory_df is None or len(trajectory_df) == 0:
            logger.warning(f"Empty trajectory for {asteroid_name}")
            return None
        
        # Convert to list of points (limit to last 50 for performance)
        trajectory_points = []
        for idx, row in trajectory_df.tail(50).iterrows():
            trajectory_points.append({
                "time": row['date'].isoformat(),
                "x": float(row['x_au']),
                "y": float(row['y_au']),
                "z": float(row['z_au']),
                "distance_from_earth_km": float(row['distance_from_earth_km']),
                "velocity_km_s": float(row['speed_km_s'])
            })
        
        # Closest approach
        try:
            closest = orbital_calc.calculate_close_approach(trajectory_df)
        except Exception as close_error:
            logger.error(f"Closest approach calculation failed for {asteroid_name}: {close_error}")
            # Use minimum from trajectory
            min_idx = trajectory_df['distance_from_earth_km'].idxmin()
            closest_row = trajectory_df.loc[min_idx]
            closest = {
                'date': closest_row['date'],
                'distance_km': closest_row['distance_from_earth_km'],
                'distance_lunar': closest_row['distance_from_earth_km'] / 384400,
                'speed_km_s': closest_row['speed_km_s'],
                'is_impact': False
            }
        
        # Calculate average diameter
        diameter_min = safe_float(asteroid_row.get('diameter_min_m'), 50)
        diameter_max = safe_float(asteroid_row.get('diameter_max_m'), 50)
        diameter = (diameter_min + diameter_max) / 2
        
        velocity = safe_float(asteroid_row.get('relative_velocity_km_s'), 20)
        
        # ML Prediction (optional, skip if fails)
        predictions = None
        if predictor and diameter > 0 and velocity > 0:
            try:
                predictions = predictor.predict_from_parameters(
                    diameter_m=diameter,
                    velocity_km_s=velocity,
                    distance_km=closest['distance_km']
                )
            except Exception as pred_error:
                logger.warning(f"ML prediction failed for {asteroid_name}: {pred_error}")
        
        result = {
            "asteroid_id": str(asteroid_row.get('id', 'unknown')),
            "asteroid_name": asteroid_name,
            "diameter_m": float(diameter),
            "is_hazardous": bool(asteroid_row.get('is_potentially_hazardous', False)),
            "trajectory_points": trajectory_points,
            "closest_approach": {
                "date": closest['date'].isoformat() if hasattr(closest['date'], 'isoformat') else str(closest['date']),
                "distance_km": float(closest['distance_km']),
                "distance_lunar": float(closest['distance_lunar']),
                "velocity_km_s": float(closest['speed_km_s']),
                "is_impact": bool(closest['is_impact'])
            },
            "impact_prediction": predictions,
            "orbital_elements": orbital_elements
        }
        
        logger.info(f"✓ Successfully processed {asteroid_name}")
        return result
        
    except Exception as e:
        logger.error(f"Critical error processing asteroid: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None

def calculate_detailed_trajectory(asteroid_data, days=30):
    """
    Calculate detailed trajectory with high resolution
    
    Parameters:
    - asteroid_data: Asteroid data from NASA API
    - days: Number of days to calculate
    
    Returns complete trajectory response
    """
    try:
        # Extract orbital elements from NASA data
        orbital_data = asteroid_data.get('orbital_data', {})
        
        orbital_elements = {
            'semi_major_axis': float(orbital_data.get('semi_major_axis', 1.0)),
            'eccentricity': float(orbital_data.get('eccentricity', 0.2)),
            'inclination': float(orbital_data.get('inclination', 5.0)),
            'ascending_node_longitude': float(orbital_data.get('ascending_node_longitude', 0)),
            'perihelion_argument': float(orbital_data.get('perihelion_argument', 0)),
            'mean_anomaly': float(orbital_data.get('mean_anomaly', 0)),
            'orbital_period': float(orbital_data.get('orbital_period', 365.25))
        }
        
        # Calculate trajectory with higher resolution
        start_date = datetime.now()
        end_date = start_date + timedelta(days=days)
        
        trajectory_df = orbital_calc.propagate_orbit(
            orbital_elements,
            start_date,
            end_date,
            time_step_days=0.25  # 6 hour intervals for detailed view
        )
        
        # Convert to trajectory points
        trajectory_points = []
        for idx, row in trajectory_df.iterrows():
            trajectory_points.append({
                "time": row['date'].isoformat(),
                "x": float(row['x_au']),
                "y": float(row['y_au']),
                "z": float(row['z_au']),
                "distance_from_earth_km": float(row['distance_from_earth_km']),
                "velocity_km_s": float(row['speed_km_s'])
            })
        
        # Get closest approach
        closest = orbital_calc.calculate_close_approach(trajectory_df)
        
        # Extract physical parameters
        diameter_data = asteroid_data.get('estimated_diameter', {}).get('meters', {})
        diameter = (float(diameter_data.get('estimated_diameter_min', 50)) + 
                   float(diameter_data.get('estimated_diameter_max', 50))) / 2
        
        close_approach_data = asteroid_data.get('close_approach_data', [{}])[0]
        velocity = float(close_approach_data.get('relative_velocity', {}).get('kilometers_per_second', 20))
        
        # ML Predictions
        predictions = None
        if predictor:
            try:
                predictions = predictor.predict_from_parameters(
                    diameter_m=diameter,
                    velocity_km_s=velocity,
                    distance_km=closest['distance_km']
                )
            except Exception as e:
                logger.warning(f"Prediction failed: {e}")
        
        return {
            "asteroid_id": str(asteroid_data.get('id', 'unknown')),
            "asteroid_name": str(asteroid_data.get('name', 'Unknown')),
            "diameter_m": diameter,
            "is_hazardous": bool(asteroid_data.get('is_potentially_hazardous_asteroid', False)),
            "trajectory_points": trajectory_points,
            "closest_approach": {
                "date": closest['date'].isoformat(),
                "distance_km": float(closest['distance_km']),
                "distance_lunar": float(closest['distance_lunar']),
                "velocity_km_s": float(closest['speed_km_s']),
                "is_impact": bool(closest['is_impact'])
            },
            "impact_prediction": predictions,
            "orbital_elements": orbital_elements
        }
        
    except Exception as e:
        logger.error(f"Detailed trajectory calculation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Trajectory calculation failed: {str(e)}")

def create_synthetic_orbit(distance_km, velocity_km_s, days_to_impact):
    """
    Create synthetic orbital elements for simulation
    
    Parameters:
    - distance_km: Initial distance from Earth
    - velocity_km_s: Relative velocity
    - days_to_impact: Time until closest approach
    """
    # Convert to AU
    distance_au = distance_km / 1.496e8
    
    # Create elliptical orbit that approaches Earth
    # Semi-major axis based on distance
    a = max(0.5, 1.0 + distance_au / 20)
    
    # Eccentricity to create approach
    e = min(0.9, 0.1 + distance_au / 10)
    
    # Calculate orbital period (Kepler's 3rd law)
    period_years = a ** 1.5
    period_days = period_years * 365.25
    
    orbital_elements = {
        'semi_major_axis': a,
        'eccentricity': e,
        'inclination': 5.0,  # Slight inclination
        'ascending_node_longitude': 0,
        'perihelion_argument': 90,  # Approach from side
        'mean_anomaly': 0,
        'orbital_period': period_days
    }
    
    return orbital_elements

# Main execution
if __name__ == "__main__":
    import uvicorn
    
    print("="*70)
    print("TRAJECTORY SIMULATION API")
    print("="*70)
    print(f"Orbital Calculator: {'✓' if orbital_calc else '✗'}")
    print(f"ML Predictor: {'✓' if predictor else '✗'}")
    print(f"NASA Collector: {'✓' if nasa_collector else '✗'}")
    print("="*70)
    print("\nAPI will be available at:")
    print("  http://localhost:8001")
    print("  http://localhost:8001/docs (API documentation)")
    print("="*70)
    
    uvicorn.run(app, host="0.0.0.0", port=8001, log_level="info")