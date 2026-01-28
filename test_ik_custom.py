import numpy as np
import sys
import os

# Ensure we can import from current directory
sys.path.append(os.getcwd())

try:
    from kinematics import DobotGeometricIK
except ImportError:
    print("Error: Could not import kinematics.py. Make sure it's in the same directory.")
    sys.exit(1)

def test_ik():
    print("="*60)
    print("      Dobot Magician E6 - Custom IK Verification")
    print("="*60)
    
    ik = DobotGeometricIK()
    
    # Define test cases: (x, y, z, roll, pitch, yaw)
    test_cases = [
        # 1. Home-ish Position (Stretched forward)
        {"pos": [0.25, 0.0, 0.20], "rpy": [0, 0, 0], "desc": "Forward Stretch"},
        
        # 2. High Up
        {"pos": [0.20, 0.0, 0.40], "rpy": [0, 0, 0], "desc": "High Position"},
        
        # 3. Side Reach (Left)
        {"pos": [0.0, 0.20, 0.20], "rpy": [0, 0, np.pi/2], "desc": "Left Reach (Yaw 90)"},
        
        # 4. Low Pick
        {"pos": [0.20, 0.0, 0.05], "rpy": [0, np.pi/4, 0], "desc": "Low Pick (Pitch 45)"},
    ]
    
    for i, case in enumerate(test_cases):
        print(f"\nTest Case {i+1}: {case['desc']}")
        print(f"  Target Pos: {case['pos']}")
        print(f"  Target RPY: {np.degrees(case['rpy']).tolist()} deg")
        
        try:
            joints = ik.calculate_joints(case['pos'], case['rpy'])
            print(f"  [OK] Result Joints: {['%.2f' % j for j in joints]}")
            
            # Simple validity check
            if any(math.isnan(j) for j in joints):
                print("  [ERROR] NaN values detected")
            else:
                pass
                
        except Exception as e:
            print(f"  [ERROR] Calculation Error: {e}")
            import traceback
            traceback.print_exc()

import math
if __name__ == "__main__":
    test_ik()
