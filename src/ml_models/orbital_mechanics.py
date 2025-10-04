"""
Orbital Mechanics Calculator
Calculates asteroid trajectories using Keplerian orbital elements
Based on NASA's orbital propagation methods
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from datetime import datetime, timedelta
import json

class OrbitalMechanics:
    def __init__(self):
        """Initialize orbital mechanics calculator"""
        
        # Physical constants
        self.MU_SUN = 1.32712440018e20  # Sun's gravitational parameter (m^3/s^2)
        self.MU_EARTH = 3.986004418e14  # Earth's gravitational parameter (m^3/s^2)
        self.AU_TO_M = 1.495978707e11   # Astronomical Unit to meters
        self.AU_TO_KM = 1.495978707e8   # Astronomical Unit to kilometers
        self.EARTH_RADIUS_KM = 6371     # Earth's radius in km
        self.EARTH_RADIUS_AU = self.EARTH_RADIUS_KM / self.AU_TO_KM
        
        print("✓ Orbital Mechanics Calculator initialized")
    
    def keplerian_to_cartesian(self, a, e, i, omega, Omega, M, mu=None):
        """
        Convert Keplerian orbital elements to Cartesian coordinates
        
        Parameters:
        -----------
        a : float
            Semi-major axis (AU)
        e : float
            Eccentricity (0-1)
        i : float
            Inclination (degrees)
        omega : float
            Argument of perihelion (degrees)
        Omega : float
            Longitude of ascending node (degrees)
        M : float
            Mean anomaly (degrees)
        mu : float, optional
            Gravitational parameter (default: Sun)
        
        Returns:
        --------
        position : numpy array
            [x, y, z] in AU
        velocity : numpy array
            [vx, vy, vz] in AU/day
        """
        
        if mu is None:
            mu = self.MU_SUN
        
        # Convert angles to radians
        i_rad = np.radians(i)
        omega_rad = np.radians(omega)
        Omega_rad = np.radians(Omega)
        M_rad = np.radians(M)
        
        # Convert semi-major axis to meters
        a_m = a * self.AU_TO_M
        
        # Solve Kepler's equation for Eccentric Anomaly
        E = self.solve_kepler_equation(M_rad, e)
        
        # Calculate true anomaly
        nu = 2 * np.arctan2(
            np.sqrt(1 + e) * np.sin(E/2),
            np.sqrt(1 - e) * np.cos(E/2)
        )
        
        # Distance from focus (Sun)
        r = a_m * (1 - e * np.cos(E))
        
        # Position in orbital plane
        x_orbital = r * np.cos(nu)
        y_orbital = r * np.sin(nu)
        z_orbital = 0
        
        # Velocity in orbital plane
        h = np.sqrt(mu * a_m * (1 - e**2))  # Specific angular momentum
        vx_orbital = -(mu / h) * np.sin(nu)
        vy_orbital = (mu / h) * (e + np.cos(nu))
        vz_orbital = 0
        
        # Rotation matrices for coordinate transformation
        cos_omega = np.cos(omega_rad)
        sin_omega = np.sin(omega_rad)
        cos_Omega = np.cos(Omega_rad)
        sin_Omega = np.sin(Omega_rad)
        cos_i = np.cos(i_rad)
        sin_i = np.sin(i_rad)
        
        # Transform position to inertial frame
        x = (cos_omega * cos_Omega - sin_omega * sin_Omega * cos_i) * x_orbital + \
            (-sin_omega * cos_Omega - cos_omega * sin_Omega * cos_i) * y_orbital
        
        y = (cos_omega * sin_Omega + sin_omega * cos_Omega * cos_i) * x_orbital + \
            (-sin_omega * sin_Omega + cos_omega * cos_Omega * cos_i) * y_orbital
        
        z = (sin_omega * sin_i) * x_orbital + (cos_omega * sin_i) * y_orbital
        
        # Transform velocity to inertial frame
        vx = (cos_omega * cos_Omega - sin_omega * sin_Omega * cos_i) * vx_orbital + \
             (-sin_omega * cos_Omega - cos_omega * sin_Omega * cos_i) * vy_orbital
        
        vy = (cos_omega * sin_Omega + sin_omega * cos_Omega * cos_i) * vx_orbital + \
             (-sin_omega * sin_Omega + cos_omega * cos_Omega * cos_i) * vy_orbital
        
        vz = (sin_omega * sin_i) * vx_orbital + (cos_omega * sin_i) * vy_orbital
        
        # Convert to AU and AU/day
        position = np.array([x, y, z]) / self.AU_TO_M
        velocity = np.array([vx, vy, vz]) / self.AU_TO_M * 86400  # m/s to AU/day
        
        return position, velocity
    
    def solve_kepler_equation(self, M, e, tolerance=1e-8, max_iterations=100):
        """
        Solve Kepler's equation: M = E - e*sin(E)
        Using Newton-Raphson method
        
        Parameters:
        -----------
        M : float
            Mean anomaly (radians)
        e : float
            Eccentricity
        tolerance : float
            Convergence tolerance
        max_iterations : int
            Maximum iterations
        
        Returns:
        --------
        E : float
            Eccentric anomaly (radians)
        """
        
        # Initial guess
        if e < 0.8:
            E = M
        else:
            E = np.pi
        
        # Newton-Raphson iteration
        for iteration in range(max_iterations):
            f = E - e * np.sin(E) - M
            f_prime = 1 - e * np.cos(E)
            
            E_new = E - f / f_prime
            
            if abs(E_new - E) < tolerance:
                return E_new
            
            E = E_new
        
        # If not converged, return best guess
        print(f"⚠️ Kepler equation didn't converge after {max_iterations} iterations")
        return E
    
    def propagate_orbit(self, orbital_elements, start_date, end_date, time_step_days=1):
        """
        Propagate orbital trajectory over time
        
        Parameters:
        -----------
        orbital_elements : dict
            Dictionary containing:
            - semi_major_axis (AU)
            - eccentricity
            - inclination (degrees)
            - perihelion_argument (degrees)
            - ascending_node_longitude (degrees)
            - mean_anomaly (degrees at epoch)
            - orbital_period (days) - optional
        start_date : datetime
            Start time
        end_date : datetime
            End time
        time_step_days : float
            Time step in days
        
        Returns:
        --------
        trajectory : pandas DataFrame
            Columns: date, x_au, y_au, z_au, vx, vy, vz, distance_from_earth, etc.
        """
        
        # Extract orbital elements
        a = float(orbital_elements.get('semi_major_axis', 1.0))
        e = float(orbital_elements.get('eccentricity', 0.2))
        i = float(orbital_elements.get('inclination', 5.0))
        omega = float(orbital_elements.get('perihelion_argument', 0.0))
        Omega = float(orbital_elements.get('ascending_node_longitude', 0.0))
        M0 = float(orbital_elements.get('mean_anomaly', 0.0))
        
        # Calculate orbital period using Kepler's third law
        # T^2 = a^3 (when T is in years and a is in AU)
        if 'orbital_period' in orbital_elements:
            period_days = float(orbital_elements['orbital_period'])
        else:
            period_years = np.sqrt(a**3)
            period_days = period_years * 365.25
        
        # Mean motion (degrees per day)
        n = 360.0 / period_days
        
        print(f"\nPropagating orbit:")
        print(f"  Semi-major axis: {a:.3f} AU")
        print(f"  Eccentricity: {e:.3f}")
        print(f"  Inclination: {i:.1f}°")
        print(f"  Orbital period: {period_days:.1f} days")
        print(f"  Time range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
        
        # Generate time points
        current_date = start_date
        trajectory = []
        
        # Earth's position (simplified - circular orbit at 1 AU)
        earth_orbital_period = 365.25
        earth_n = 360.0 / earth_orbital_period
        
        step_count = 0
        while current_date <= end_date:
            # Days since epoch
            days_since_epoch = (current_date - start_date).total_seconds() / 86400
            
            # Update mean anomaly
            M = (M0 + n * days_since_epoch) % 360
            
            # Calculate position and velocity
            pos, vel = self.keplerian_to_cartesian(a, e, i, omega, Omega, M)
            
            # Earth's position (simplified circular orbit)
            earth_angle = (earth_n * days_since_epoch) % 360
            earth_angle_rad = np.radians(earth_angle)
            earth_pos = np.array([
                np.cos(earth_angle_rad),
                np.sin(earth_angle_rad),
                0
            ])
            
            # Calculate distance from Earth
            relative_pos = pos - earth_pos
            distance_from_earth_au = np.linalg.norm(relative_pos)
            distance_from_earth_km = distance_from_earth_au * self.AU_TO_KM
            
            # Relative velocity
            relative_velocity_au_day = vel  # Simplified
            relative_velocity_km_s = np.linalg.norm(vel) * self.AU_TO_KM / 86400
            
            # Distance from Sun
            distance_from_sun_au = np.linalg.norm(pos)
            
            # Check for potential impact
            is_near_earth = distance_from_earth_au < 0.05  # Within 0.05 AU
            is_very_close = distance_from_earth_km < 1000000  # Within 1 million km
            
            trajectory.append({
                'date': current_date,
                'days_since_epoch': days_since_epoch,
                
                # Asteroid position
                'x_au': pos[0],
                'y_au': pos[1],
                'z_au': pos[2],
                
                # Asteroid velocity
                'vx_au_day': vel[0],
                'vy_au_day': vel[1],
                'vz_au_day': vel[2],
                
                # Earth position
                'earth_x_au': earth_pos[0],
                'earth_y_au': earth_pos[1],
                'earth_z_au': earth_pos[2],
                
                # Distances
                'distance_from_sun_au': distance_from_sun_au,
                'distance_from_earth_au': distance_from_earth_au,
                'distance_from_earth_km': distance_from_earth_km,
                'distance_from_earth_lunar': distance_from_earth_km / 384400,
                
                # Velocities
                'speed_km_s': relative_velocity_km_s,
                'speed_km_h': relative_velocity_km_s * 3600,
                
                # Flags
                'is_near_earth': is_near_earth,
                'is_very_close': is_very_close,
                
                # Orbital elements at this time
                'mean_anomaly': M
            })
            
            current_date += timedelta(days=time_step_days)
            step_count += 1
        
        df = pd.DataFrame(trajectory)
        print(f"✓ Calculated {len(df)} trajectory points")
        
        return df
    
    def calculate_close_approach(self, trajectory_df):
        """
        Find closest approach to Earth from trajectory
        
        Parameters:
        -----------
        trajectory_df : pandas DataFrame
            Trajectory data from propagate_orbit
        
        Returns:
        --------
        dict : Close approach information
        """
        
        # Find minimum distance
        min_distance_idx = trajectory_df['distance_from_earth_au'].idxmin()
        closest_approach = trajectory_df.loc[min_distance_idx]
        
        # Check if it's an impact
        is_impact = closest_approach['distance_from_earth_km'] < self.EARTH_RADIUS_KM
        
        # Get context (before and after)
        context_window = 5
        start_idx = max(0, min_distance_idx - context_window)
        end_idx = min(len(trajectory_df), min_distance_idx + context_window + 1)
        context_data = trajectory_df.iloc[start_idx:end_idx]
        
        result = {
            'date': closest_approach['date'],
            'distance_au': closest_approach['distance_from_earth_au'],
            'distance_km': closest_approach['distance_from_earth_km'],
            'distance_lunar': closest_approach['distance_from_earth_lunar'],
            'distance_earth_radii': closest_approach['distance_from_earth_km'] / self.EARTH_RADIUS_KM,
            'speed_km_s': closest_approach['speed_km_s'],
            'is_impact': is_impact,
            'position': [
                closest_approach['x_au'],
                closest_approach['y_au'],
                closest_approach['z_au']
            ],
            'velocity': [
                closest_approach['vx_au_day'],
                closest_approach['vy_au_day'],
                closest_approach['vz_au_day']
            ],
            'context': context_data[['date', 'distance_from_earth_km', 'speed_km_s']].to_dict('records')
        }
        
        return result
    
    def calculate_impact_angle(self, velocity_vector, position_vector):
        """
        Calculate impact angle relative to Earth's surface
        
        Parameters:
        -----------
        velocity_vector : array
            Velocity vector at impact
        position_vector : array
            Position vector at impact (relative to Earth center)
        
        Returns:
        --------
        angle : float
            Impact angle in degrees (0 = grazing, 90 = vertical)
        """
        
        # Normalize vectors
        v_norm = velocity_vector / np.linalg.norm(velocity_vector)
        p_norm = position_vector / np.linalg.norm(position_vector)
        
        # Angle between velocity and radial direction
        cos_angle = np.dot(v_norm, p_norm)
        angle_rad = np.arccos(np.clip(cos_angle, -1, 1))
        
        # Convert to impact angle (90 - angle from surface)
        impact_angle = 90 - np.degrees(angle_rad)
        
        return abs(impact_angle)
    
    def plot_orbit_3d(self, trajectory_df, title="Asteroid Orbit"):
        """
        Create 3D visualization of orbital trajectory
        
        Parameters:
        -----------
        trajectory_df : pandas DataFrame
            Trajectory data
        title : str
            Plot title
        """
        
        fig = plt.figure(figsize=(15, 12))
        
        # 3D orbit plot
        ax1 = fig.add_subplot(221, projection='3d')
        
        # Plot asteroid orbit
        ax1.plot(trajectory_df['x_au'], 
                trajectory_df['y_au'], 
                trajectory_df['z_au'], 
                'b-', linewidth=1.5, label='Asteroid orbit')
        
        # Plot Earth orbit
        ax1.plot(trajectory_df['earth_x_au'],
                trajectory_df['earth_y_au'],
                trajectory_df['earth_z_au'],
                'g--', linewidth=1, alpha=0.5, label='Earth orbit')
        
        # Plot Sun
        ax1.scatter(0, 0, 0, color='yellow', s=200, marker='*', label='Sun')
        
        # Plot closest approach
        min_idx = trajectory_df['distance_from_earth_au'].idxmin()
        ax1.scatter(trajectory_df.loc[min_idx, 'x_au'],
                   trajectory_df.loc[min_idx, 'y_au'],
                   trajectory_df.loc[min_idx, 'z_au'],
                   color='red', s=100, marker='o', label='Closest approach')
        
        ax1.set_xlabel('X (AU)')
        ax1.set_ylabel('Y (AU)')
        ax1.set_zlabel('Z (AU)')
        ax1.set_title('3D Orbital Path')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # XY plane view
        ax2 = fig.add_subplot(222)
        ax2.plot(trajectory_df['x_au'], trajectory_df['y_au'], 'b-', linewidth=1.5, label='Asteroid')
        ax2.plot(trajectory_df['earth_x_au'], trajectory_df['earth_y_au'], 'g--', linewidth=1, alpha=0.5, label='Earth')
        ax2.scatter(0, 0, color='yellow', s=200, marker='*', label='Sun')
        ax2.scatter(trajectory_df.loc[min_idx, 'x_au'],
                   trajectory_df.loc[min_idx, 'y_au'],
                   color='red', s=100, marker='o', label='Closest')
        
        # Draw reference circle
        theta = np.linspace(0, 2*np.pi, 100)
        ax2.plot(np.cos(theta), np.sin(theta), 'k:', alpha=0.3, linewidth=0.5)
        
        ax2.set_xlabel('X (AU)')
        ax2.set_ylabel('Y (AU)')
        ax2.set_title('Top View (XY Plane)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.axis('equal')
        
        # Distance from Earth over time
        ax3 = fig.add_subplot(223)
        ax3.plot(trajectory_df['date'], trajectory_df['distance_from_earth_au'], 'b-', linewidth=2)
        ax3.axhline(y=0.05, color='r', linestyle='--', alpha=0.5, label='0.05 AU (Near-Earth)')
        ax3.scatter(trajectory_df.loc[min_idx, 'date'],
                   trajectory_df.loc[min_idx, 'distance_from_earth_au'],
                   color='red', s=100, marker='o', zorder=5)
        ax3.set_xlabel('Date')
        ax3.set_ylabel('Distance from Earth (AU)')
        ax3.set_title('Earth Distance Over Time')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)
        
        # Speed over time
        ax4 = fig.add_subplot(224)
        ax4.plot(trajectory_df['date'], trajectory_df['speed_km_s'], 'g-', linewidth=2)
        ax4.scatter(trajectory_df.loc[min_idx, 'date'],
                   trajectory_df.loc[min_idx, 'speed_km_s'],
                   color='red', s=100, marker='o', zorder=5)
        ax4.set_xlabel('Date')
        ax4.set_ylabel('Speed (km/s)')
        ax4.set_title('Orbital Speed Over Time')
        ax4.grid(True, alpha=0.3)
        plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        return fig
    
    def save_trajectory(self, trajectory_df, filename):
        """Save trajectory data to CSV"""
        trajectory_df.to_csv(filename, index=False)
        print(f"✓ Trajectory saved to {filename}")
    
    def generate_orbit_report(self, orbital_elements, close_approach_info):
        """
        Generate detailed orbital analysis report
        """
        
        report = f"""
========================================
    ORBITAL ANALYSIS REPORT
========================================

ORBITAL ELEMENTS:
-----------------
Semi-major Axis: {orbital_elements.get('semi_major_axis', 'N/A')} AU
Eccentricity: {orbital_elements.get('eccentricity', 'N/A')}
Inclination: {orbital_elements.get('inclination', 'N/A')}°
Perihelion Argument: {orbital_elements.get('perihelion_argument', 'N/A')}°
Ascending Node: {orbital_elements.get('ascending_node_longitude', 'N/A')}°
Orbital Period: {orbital_elements.get('orbital_period', 'N/A')} days

CLOSE APPROACH:
---------------
Date: {close_approach_info['date'].strftime('%Y-%m-%d %H:%M:%S')}
Distance: {close_approach_info['distance_km']:,.0f} km
         {close_approach_info['distance_lunar']:.2f} lunar distances
         {close_approach_info['distance_earth_radii']:.1f} Earth radii
         {close_approach_info['distance_au']:.6f} AU

Relative Velocity: {close_approach_info['speed_km_s']:.2f} km/s
                  {close_approach_info['speed_km_s'] * 3600:.0f} km/h

IMPACT ASSESSMENT:
------------------
Impact Risk: {'YES - IMPACT PREDICTED' if close_approach_info['is_impact'] else 'NO - SAFE FLYBY'}
"""
        
        if close_approach_info['is_impact']:
            report += f"""
⚠️⚠️⚠️ IMPACT WARNING ⚠️⚠️⚠️
This trajectory indicates a collision with Earth!
Impact velocity: {close_approach_info['speed_km_s']:.2f} km/s
"""
        elif close_approach_info['distance_lunar'] < 1:
            report += f"""
⚠️ VERY CLOSE APPROACH
Passes within lunar orbit!
"""
        
        report += """
========================================
"""
        
        return report


# Test the orbital mechanics
if __name__ == "__main__":
    print("="*60)
    print("ORBITAL MECHANICS CALCULATOR TEST")
    print("="*60)
    
    mechanics = OrbitalMechanics()
    
    # Test Case 1: Apophis-like orbit
    print("\n--- Test 1: Apophis-like Asteroid ---")
    
    apophis_elements = {
        'semi_major_axis': 0.9227,
        'eccentricity': 0.1915,
        'inclination': 3.34,
        'ascending_node_longitude': 204.43,
        'perihelion_argument': 126.42,
        'mean_anomaly': 0,
        'orbital_period': 324.0
    }
    
    # Propagate for 1 year
    start_date = datetime.now()
    end_date = start_date + timedelta(days=365)
    
    trajectory = mechanics.propagate_orbit(
        apophis_elements,
        start_date,
        end_date,
        time_step_days=1
    )
    
    # Find closest approach
    closest = mechanics.calculate_close_approach(trajectory)
    
    print(f"\n=== CLOSEST APPROACH ===")
    print(f"Date: {closest['date'].strftime('%Y-%m-%d')}")
    print(f"Distance: {closest['distance_km']:,.0f} km")
    print(f"          {closest['distance_lunar']:.2f} lunar distances")
    print(f"Speed: {closest['speed_km_s']:.2f} km/s")
    print(f"Impact: {'YES ⚠️' if closest['is_impact'] else 'NO ✓'}")
    
    # Generate report
    report = mechanics.generate_orbit_report(apophis_elements, closest)
    print(report)
    
    # Save trajectory
    mechanics.save_trajectory(trajectory, 'data/processed/apophis_trajectory.csv')
    
    # Plot orbit
    print("\nGenerating 3D visualization...")
    fig = mechanics.plot_orbit_3d(trajectory, "Apophis-like Asteroid Orbit")
    plt.savefig('apophis_orbit_3d.png', dpi=150, bbox_inches='tight')
    print("✓ Plot saved to apophis_orbit_3d.png")
    
    # Test Case 2: Near-miss scenario
    print("\n--- Test 2: Near-Miss Scenario ---")
    
    near_miss_elements = {
        'semi_major_axis': 1.1,
        'eccentricity': 0.3,
        'inclination': 10.0,
        'ascending_node_longitude': 180,
        'perihelion_argument': 90,
        'mean_anomaly': 0,
        'orbital_period': 400
    }
    
    trajectory2 = mechanics.propagate_orbit(
        near_miss_elements,
        start_date,
        end_date,
        time_step_days=0.5
    )
    
    closest2 = mechanics.calculate_close_approach(trajectory2)
    
    print(f"\nNearest approach: {closest2['distance_km']:,.0f} km on {closest2['date'].strftime('%Y-%m-%d')}")
    
    print("\n" + "="*60)
    print("✓ ALL ORBITAL MECHANICS TESTS COMPLETE!")
    print("="*60)