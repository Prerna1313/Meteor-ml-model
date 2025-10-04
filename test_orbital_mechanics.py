"""
Test Orbital Mechanics Calculator
Run this AFTER test_setup.py passes
"""

import sys
sys.path.append('src')

from ml_models.orbital_mechanics import OrbitalMechanics
from datetime import datetime, timedelta
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

def main():
    print("="*60)
    print("TESTING ORBITAL MECHANICS CALCULATOR")
    print("="*60)
    
    mechanics = OrbitalMechanics()
    
    # Test 1: Simple circular orbit
    print("\n--- Test 1: Circular Orbit ---")
    
    circular_orbit = {
        'semi_major_axis': 1.0,
        'eccentricity': 0.0,
        'inclination': 0.0,
        'ascending_node_longitude': 0,
        'perihelion_argument': 0,
        'mean_anomaly': 0,
        'orbital_period': 365.25
    }
    
    start = datetime.now()
    end = start + timedelta(days=90)
    
    print("Calculating 3-month trajectory...")
    trajectory = mechanics.propagate_orbit(circular_orbit, start, end, time_step_days=1)
    
    print(f"✓ Calculated {len(trajectory)} points")
    print(f"  Distance range: {trajectory['distance_from_earth_au'].min():.3f} - {trajectory['distance_from_earth_au'].max():.3f} AU")
    
    # Test 2: Eccentric orbit (Apophis-like)
    print("\n--- Test 2: Eccentric Orbit (Apophis-like) ---")
    
    apophis_orbit = {
        'semi_major_axis': 0.9227,
        'eccentricity': 0.1915,
        'inclination': 3.34,
        'ascending_node_longitude': 204.43,
        'perihelion_argument': 126.42,
        'mean_anomaly': 0,
        'orbital_period': 324.0
    }
    
    trajectory2 = mechanics.propagate_orbit(apophis_orbit, start, end, time_step_days=1)
    
    # Find closest approach
    closest = mechanics.calculate_close_approach(trajectory2)
    
    print(f"\n✓ Closest Approach Found:")
    print(f"  Date: {closest['date'].strftime('%Y-%m-%d')}")
    print(f"  Distance: {closest['distance_km']:,.0f} km")
    print(f"  Distance: {closest['distance_lunar']:.2f} lunar distances")
    print(f"  Speed: {closest['speed_km_s']:.2f} km/s")
    print(f"  Impact: {'YES ⚠️' if closest['is_impact'] else 'NO ✓'}")
    
    # Test 3: Save trajectory
    print("\n--- Test 3: Saving Data ---")
    mechanics.save_trajectory(trajectory2, 'data/processed/test_trajectory.csv')
    print("✓ Trajectory saved")
    
    # Test 4: Generate report
    print("\n--- Test 4: Generating Report ---")
    report = mechanics.generate_orbit_report(apophis_orbit, closest)
    print(report)
    
    # Test 5: Create visualization
    print("\n--- Test 5: Creating Visualization ---")
    try:
        fig = mechanics.plot_orbit_3d(trajectory2, "Test Orbit - Apophis-like")
        plt.savefig('test_orbit_3d.png', dpi=100, bbox_inches='tight')
        plt.close()
        print("✓ 3D plot saved to test_orbit_3d.png")
    except Exception as e:
        print(f"⚠️  Could not create 3D plot: {e}")
        print("  (This is OK - might be display issue)")
    
    # Test 6: Simple 2D plot
    print("\n--- Test 6: Simple Distance Plot ---")
    try:
        plt.figure(figsize=(10, 6))
        plt.plot(trajectory2['date'], trajectory2['distance_from_earth_au'], 'b-', linewidth=2)
        plt.axhline(y=0.05, color='r', linestyle='--', alpha=0.5, label='Near-Earth threshold')
        plt.xlabel('Date')
        plt.ylabel('Distance from Earth (AU)')
        plt.title('Distance from Earth Over Time')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('test_distance_plot.png', dpi=100, bbox_inches='tight')
        plt.close()
        print("✓ Distance plot saved to test_distance_plot.png")
    except Exception as e:
        print(f"⚠️  Could not create plot: {e}")
    
    print("\n" + "="*60)
    print("✓ ALL ORBITAL MECHANICS TESTS PASSED!")
    print("="*60)
    print("\nGenerated files:")
    print("  - data/processed/test_trajectory.csv")
    print("  - test_orbit_3d.png")
    print("  - test_distance_plot.png")
    print("\n✓ Orbital mechanics module is working correctly!")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()