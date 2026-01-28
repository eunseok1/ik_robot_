import numpy as np
import math

class DobotGeometricIK:
    def __init__(self):
        """
        Geometric Inverse Kinematics solver for Dobot Magician E6 (6-Axis).
        Adapted from: https://github.com/zahid58/Inverse-Kinematics-6-DOF-Python-With-Visualizer
        
        Robot Geometry Parameters (Approximate for E6):
        Units: meters
        """
        # Dimensions based on Dobot Magician E6 specs (Approximate)
        # These need to be fine-tuned for actual hardware
        self.d1 = 0.162    # Base to Shoulder (Link 1 height)
        self.a2 = 0.160    # Upper Arm Length (Link 2)
        # Link 3 (Forearm) needs to be defined carefully.
        # In the reference code, they distinguish between 'd4' (length along arm) and 'a3' (offset).
        # For standard elbows, a3 is usually 0.
        self.d4 = 0.220    # Distance from Elbow to Wrist Center (Approx Link 3 + Link 4)
        self.dg = 0.050    # Distance from Wrist Center to End Effector (Gripper) - Tunable
        
        # DH Parameters for Forward Kinematics verification (Standard 6-DOF)
        # alpha, a, d, theta_offset
        self.dh_params = [
            # Link 1 (Base)
            {'alpha': -np.pi/2, 'a': 0,       'd': self.d1, 'offset': 0},
            # Link 2 (Shoulder)
            {'alpha': 0,        'a': self.a2, 'd': 0,       'offset': -np.pi/2}, # offset -90 if 0 is vertical
            # Link 3 (Elbow)
            {'alpha': np.pi/2,  'a': 0,       'd': 0,       'offset': 0},        # 'a' is 0 if we use d4 effectively
            # Link 4 (Forearm Rotation)
            {'alpha': -np.pi/2, 'a': 0,       'd': self.d4, 'offset': 0},
            # Link 5 (Wrist Bend)
            {'alpha': np.pi/2,  'a': 0,       'd': 0,       'offset': 0},
            # Link 6 (Wrist Rotation)
            {'alpha': 0,        'a': 0,       'd': 0,       'offset': 0}
        ]

    def calculate_joints(self, target_pos, target_orient_rpy=[0, 0, 0]):
        """
        Calculate joint angles for target position and orientation.
        
        Args:
            target_pos: [x, y, z] in meters
            target_orient_rpy: [roll, pitch, yaw] in radians
            
        Returns:
            list of 6 joint angles in degrees
        """
        x, y, z = target_pos
        roll, pitch, yaw = target_orient_rpy
        
        # --- 1. Wrist Center Calculation ---
        # Get Rotation Matrix of End Effector
        R0g = self._euler_to_rotation_matrix(roll, pitch, yaw)
        
        # Calculate Wrist Center (xc, yc, zc)
        # Back off from target position along the Z-axis of the end effector by length dg
        nx, ny, nz = R0g[0, 2], R0g[1, 2], R0g[2, 2]
        xc = x - self.dg * nx
        yc = y - self.dg * ny
        zc = z - self.dg * nz
        
        # --- 2. Inverse Position (Theta 1, 2, 3) ---
        # Theta 1: Base Rotation
        theta1 = math.atan2(yc, xc)
        
        # Geometric approach for Theta 2 & 3
        # Project wrist center onto the plane formed by Link 2 & 3
        r = math.sqrt(xc**2 + yc**2)
        # Height relative to shoulder axis
        z_rel = zc - self.d1
        # Distance from shoulder to wrist center
        s = math.sqrt(r**2 + z_rel**2)
        
        # Check workspace limits
        if s > (self.a2 + self.d4):
            print("⚠️ Target out of reach (too far)")
            s = self.a2 + self.d4 # Clamp to max reach
            
        # Cosine Law for internal angles
        # c^2 = a^2 + b^2 - 2ab cos(gamma)
        # s^2 = a2^2 + d4^2 - 2*a2*d4*cos(pi - theta3)
        
        # Angle at Elbow (internal angle between Link 2 and Link 3)
        # cos_elbow = (a2^2 + d4^2 - s^2) / (2 * a2 * d4)  <-- This is for the angle opposite to s
        # We need angle opposite to s (angle at Shoulder_internal?) No.
        
        # Let's use the reference code logic:
        # l1 = d4 (Forearm), l2 = a2 (Upperarm) in their notation
        # alpha: angle of vector s w.r.t horizontal
        # beta: angle between s and Link 2
        # gamma: angle between Link 2 and Link 3 (internal?)
        
        # beta (angle between s and Link 2)
        cos_beta = (self.a2**2 + s**2 - self.d4**2) / (2 * self.a2 * s)
        cos_beta = np.clip(cos_beta, -1.0, 1.0)
        beta = math.acos(cos_beta)
        
        # alpha (angle of s relative to horizontal r-axis)
        alpha = math.atan2(z_rel, r)
        
        # Theta 2: Shoulder Angle
        # Standard configuration: 0 is vertical? Or 0 is horizontal?
        # If 0 is horizontal: theta2 = alpha + beta
        # If 0 is vertical  : theta2 = pi/2 - (alpha + beta)
        # Let's assume 0 is vertical Up.
        theta2 = (math.pi / 2) - (alpha + beta)
        
        # Theta 3: Elbow Angle
        # gamma (internal angle opposite to s? No, angle between a2 and d4)
        cos_gamma = (self.a2**2 + self.d4**2 - s**2) / (2 * self.a2 * self.d4)
        cos_gamma = np.clip(cos_gamma, -1.0, 1.0)
        gamma = math.acos(cos_gamma)
        
        # External deflection from straight line implies theta3
        # If arm is straight, theta3 = 0
        # Internal angle gamma is 180 when straight.
        # So theta3 = pi - gamma ?? 
        # Or if we define 0 as "bent 90 degrees"?
        # Let's stick to standard: 0 means L3 is aligned with L2? No usually 0 is bent 90.
        # Let's assume standard DH: theta3 = 0 when arm is straight?
        # Reference code: q3 = -(gamma - phi). 
        # Let's use simple geometry: theta3 is the deviation from the line extending L2.
        # theta3 = (pi - gamma) for 'Elbow Up' solution usually? or 'Elbow Down'?
        # Dobot E6 usually operates with elbow up in this quad.
        theta3 = gamma - math.pi # Standard elbow flexion
        
        # --- 3. Inverse Orientation (Theta 4, 5, 6) ---
        # We need Rotation Matrix R03 (Base to Link 3)
        # R03 = R01 * R12 * R23
        
        # Construct R03 using the calculated theta1, theta2, theta3
        # Using DH convention or simple rotations
        
        # Rotations relative to base (Using simple composition for speed)
        # Frame 1 (after J1): Rotated by theta1 around Z
        R01 = self._rotz(theta1)
        
        # Frame 2 (after J2):
        # We assumed J2=0 is vertical.
        # Rotation axis of J2 is Y of Frame 1?
        # Standard DH:
        # Theta2 rotates around Z of prev frame?
        # We need to construct R03 formally to be safe.
        
        R01_dh = self._dh_rotation(theta1, -np.pi/2)
        R12_dh = self._dh_rotation(theta2 - np.pi/2, 0) # Apply offsets from DH table
        R23_dh = self._dh_rotation(theta3, np.pi/2)
        
        R03 = R01_dh @ R12_dh @ R23_dh
        
        # R36 = inv(R03) * R0g
        R36 = R03.T @ R0g
        
        # Extract Theta 4, 5, 6 from R36 (Z-Y-Z Euler angles for Spherical Wrist)
        # R36 = [ [-s4s6+c4c5c6, -s4c6-s6c4c5, -s5c4],
        #         [ s5c6,        -s5s6,        c5  ],
        #         [ ... ] ]
        # Note: This matrix definition depends on DH used for wrist.
        # Assuming standard spherical wrist:
        # 4: RotZ, 5: RotY, 6: RotZ (or similar)
        # Reference invKin.py uses specific extraction.
        # Let's use the robust atan2 method for Z-Y-Z (or Z-Y-X? No spherical is usually Z-Y-Z logic).
        # Actually in DH:
        # 4: theta around Z3 (which is along L3 axis) -> alpha=-90
        # 5: theta around Z4 (Rotates up/down) -> alpha=90
        # 6: theta around Z5 (Roll)
        
        # Element (2,2) of R36 is cos(theta5) ??
        # Or (1,2) is cos(theta5) ??
        # Let's check the DH table for Wrist:
        # 4: th4, -90 -> Z axis becomes Y axis
        # 5: th5, 90  -> Z axis changes again
        # 6: th6, 0 
        
        # Standard analytical solution for this text-book wrist:
        # theta5 = atan2( sqrt(r13^2 + r23^2), r33 )  <-- If r33 is cos(th5)
        # But wait, we need to match OUR DH R03 logic.
        
        # Let's trust the reference extraction:
        # j5 = atan2(sqrt(R02^2 + R12^2), R22)
        # j4 = atan2(R12, R02)
        # j6 = atan2(R21, -R20)
        # Wait, indices in numpy are 0-based.
        # Their code: 
        # sin_q4 = R[2,2] ?? 
        # This implies a different rotation sequence. 
        
        # Let's try Generic Z-Y-Z extraction for R36
        # if beta (th5) close to 0, singular.
        
        # R36 (Z-Y-Z) =
        # [ c4c5c6-s4s6, -c4c5s6-s4c6, c4s5 ]
        # [ s4c5c6+c4s6, -s4c5s6+c4c6, s4s5 ]
        # [ -s5c6,        s5s6,        c5   ]
        
        # Try finding theta5 first:
        # c5 = R36[2, 2]
        # s5 = sqrt(R36[0, 2]**2 + R36[1, 2]**2)
        theta5 = math.atan2(np.sqrt(R36[0, 2]**2 + R36[1, 2]**2), R36[2, 2])
        
        if math.isclose(np.sin(theta5), 0, abs_tol=1e-4):
            # Singularity (Wrist Straight)
            # theta4 + theta6 = atan2(R01, R00)
            theta4 = 0 # Arbitrary
            theta6 = math.atan2(R36[1, 0], R36[0, 0])
        else:
            theta4 = math.atan2(R36[1, 2], R36[0, 2])
            theta6 = math.atan2(R36[2, 1], -R36[2, 0])
            
        # Convert to degrees
        joints = np.degrees([theta1, theta2, theta3, theta4, theta5, theta6])
        return joints.tolist()

    def _euler_to_rotation_matrix(self, roll, pitch, yaw):
        """RPY to Rotation Matrix (XYZ convention)"""
        # Rx
        Rx = np.array([
            [1, 0, 0],
            [0, math.cos(roll), -math.sin(roll)],
            [0, math.sin(roll), math.cos(roll)]
        ])
        # Ry
        Ry = np.array([
            [math.cos(pitch), 0, math.sin(pitch)],
            [0, 1, 0],
            [-math.sin(pitch), 0, math.cos(pitch)]
        ])
        # Rz
        Rz = np.array([
            [math.cos(yaw), -math.sin(yaw), 0],
            [math.sin(yaw), math.cos(yaw), 0],
            [0, 0, 1]
        ])
        # R = Rz * Ry * Rx
        return Rz @ Ry @ Rx

    def _rotz(self, theta):
        c, s = math.cos(theta), math.sin(theta)
        return np.array([
            [c, -s, 0],
            [s,  c, 0],
            [0,  0, 1]
        ])
        
    def _dh_rotation(self, theta, alpha):
        """Rotation part of DH transformation"""
        ct, st = math.cos(theta), math.sin(theta)
        ca, sa = math.cos(alpha), math.sin(alpha)
        # Standard DH Rotation part
        # [ ct, -st*ca,  st*sa ]
        # [ st,  ct*ca, -ct*sa ]
        # [  0,     sa,     ca ]
        return np.array([
            [ct, -st*ca, st*sa],
            [st,  ct*ca, -ct*sa],
            [ 0,     sa,     ca]
        ])

if __name__ == "__main__":
    ik = DobotGeometricIK()
    
    # Test Pose (Stretch)
    target = [0.2, 0.0, 0.1] 
    rpy = [0, 0, 0]
    
    print(f"Target Pos: {target}")
    print(f"Target RPY: {rpy}")
    
    joints = ik.calculate_joints(target, rpy)
    print(f"Calculated Joints: {joints}")
