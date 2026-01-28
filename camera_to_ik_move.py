import argparse
import math
import os
import re
import time

import numpy as np

from dobot_api import DobotApiDashboard
from kinematics import DobotGeometricIK


def _parse_floats(text):
    return [float(x) for x in re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", text)]


def _load_transform(path):
    if path.lower().endswith(".npy"):
        mat = np.load(path)
    else:
        with open(path, "r", encoding="utf-8") as f:
            vals = _parse_floats(f.read())
        if len(vals) < 16:
            raise ValueError("Transform file must contain at least 16 numbers.")
        mat = np.array(vals[:16], dtype=float).reshape(4, 4)
    if mat.shape != (4, 4):
        raise ValueError("Transform must be a 4x4 matrix.")
    return mat


def _camera_to_base(T_base_cam, cam_xyz_mm):
    x, y, z = cam_xyz_mm
    p_cam = np.array([x, y, z, 1.0], dtype=float)
    p_base = T_base_cam @ p_cam
    return p_base[:3].tolist()


def _ik_to_joints(ik_solver, base_xyz_mm, rpy_deg):
    x_mm, y_mm, z_mm = base_xyz_mm
    rx_deg, ry_deg, rz_deg = rpy_deg
    target_pos = [x_mm / 1000.0, y_mm / 1000.0, z_mm / 1000.0]
    target_orient_rpy = [
        math.radians(rx_deg),
        math.radians(ry_deg),
        math.radians(rz_deg),
    ]
    return ik_solver.calculate_joints(target_pos, target_orient_rpy)

def _parse_workspace(text):
    parts = [float(v) for v in text.split(",")]
    if len(parts) != 6:
        raise ValueError("--workspace must be xmin,xmax,ymin,ymax,zmin,zmax")
    return {
        "xmin": parts[0], "xmax": parts[1],
        "ymin": parts[2], "ymax": parts[3],
        "zmin": parts[4], "zmax": parts[5],
    }


def _in_workspace(xyz, ws):
    x, y, z = xyz
    return (ws["xmin"] <= x <= ws["xmax"] and
            ws["ymin"] <= y <= ws["ymax"] and
            ws["zmin"] <= z <= ws["zmax"])


def _require_execute(args):
    if args.execute and not args.yes:
        confirm = input("로봇이 실제로 움직입니다. 계속할까요? (type YES): ").strip()
        if confirm != "YES":
            print("취소되었습니다.")
            return False
    return args.execute


def main():
    parser = argparse.ArgumentParser(description="Camera absolute coord -> IK -> Move")
    parser.add_argument("--ip", default="192.168.5.1", help="Robot IP address")
    parser.add_argument("--port", type=int, default=29999, help="Dashboard port")
    parser.add_argument("--transform", default="hand_eye_transform.npy",
                        help="4x4 base<-camera transform (.npy or .txt)")
    parser.add_argument("--camera-point", required=True,
                        help="Camera XYZ in mm, e.g. 120,50,300")
    parser.add_argument("--rpy", default="0,0,0",
                        help="Target orientation RPY in deg, e.g. 180,0,90")
    parser.add_argument("--enable", action="store_true", help="Enable robot before move")
    parser.add_argument("--a", type=int, default=10, help="Acceleration ratio (0-100)")
    parser.add_argument("--v", type=int, default=20, help="Velocity ratio (0-100)")
    parser.add_argument("--execute", action="store_true", help="Actually move the robot")
    parser.add_argument("--yes", action="store_true", help="Skip execute confirmation prompt")
    parser.add_argument("--workspace", default="100,500,-400,400,50,500",
                        help="Workspace bounds mm: xmin,xmax,ymin,ymax,zmin,zmax")
    args = parser.parse_args()
    args.dry_run = not _require_execute(args)
    ws = _parse_workspace(args.workspace)

    if not os.path.exists(args.transform):
        raise FileNotFoundError(
            f"Transform not found: {args.transform}. "
            "Provide hand-eye transform (base<-camera) first."
        )

    cam_xyz = [float(v) for v in args.camera_point.split(",")]
    if len(cam_xyz) != 3:
        raise ValueError("--camera-point must have 3 values: x,y,z")

    rpy_deg = [float(v) for v in args.rpy.split(",")]
    if len(rpy_deg) != 3:
        raise ValueError("--rpy must have 3 values: rx,ry,rz")

    T_base_cam = _load_transform(args.transform)
    base_xyz = _camera_to_base(T_base_cam, cam_xyz)
    if not _in_workspace(base_xyz, ws):
        raise ValueError(f"Base XYZ out of workspace bounds: {base_xyz}")

    ik_solver = DobotGeometricIK()
    joints = _ik_to_joints(ik_solver, base_xyz, rpy_deg)

    print(f"Camera XYZ (mm): {cam_xyz}")
    print(f"Base XYZ (mm):   {[round(v, 3) for v in base_xyz]}")
    print(f"RPY (deg):       {rpy_deg}")
    print(f"Joints (deg):    {[round(v, 3) for v in joints]}")

    if args.dry_run:
        return

    dash = DobotApiDashboard(args.ip, args.port)
    if args.enable:
        dash.ClearError()
        time.sleep(0.3)
        dash.EnableRobot()
        time.sleep(0.5)

    resp = dash.MovJ(
        joints[0], joints[1], joints[2], joints[3], joints[4], joints[5],
        coordinateMode=1, user=0, tool=0, a=args.a, v=args.v
    )
    print(f"MovJ resp: {resp}")


if __name__ == "__main__":
    main()
