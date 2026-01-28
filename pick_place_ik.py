import argparse
import math
import re
import time

from dobot_api import DobotApiDashboard, DobotApiFeedBack
from kinematics import DobotGeometricIK


def _parse_floats(text):
    return [float(x) for x in re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", text)]


def _get_current_pose(dash):
    resp = dash.GetPose()
    vals = _parse_floats(resp)
    if len(vals) < 6:
        raise RuntimeError(f"GetPose parse failed: {resp}")
    return vals[:6]  # x,y,z,rx,ry,rz (mm, deg)


def _wait_for_stop(feedback, timeout=10.0):
    start = time.time()
    while (time.time() - start) < timeout:
        try:
            data = feedback.feedBackData()
            if data is not None and len(data) > 0:
                running_status = data["RunningStatus"][0]
                if running_status == 0:
                    time.sleep(0.05)
                    return True
        except Exception:
            pass
        time.sleep(0.01)
    return False


def _prompt_pose(label, default_pose=None):
    hint = ""
    if default_pose:
        hint = f"(Enter=현재값 {default_pose})"
    raw = input(f"{label} x,y,z,rx,ry,rz {hint}: ").strip()
    if raw == "" and default_pose:
        return default_pose
    vals = [float(v) for v in raw.split(",")]
    if len(vals) != 6:
        raise ValueError("Pose must have 6 values: x,y,z,rx,ry,rz")
    return vals


def _pose_to_joints(ik_solver, pose_mm_deg):
    x, y, z, rx, ry, rz = pose_mm_deg
    target_pos = [x / 1000.0, y / 1000.0, z / 1000.0]
    target_rpy = [math.radians(rx), math.radians(ry), math.radians(rz)]
    return ik_solver.calculate_joints(target_pos, target_rpy)


def _move_joints(dash, joints, a, v):
    return dash.MovJ(
        joints[0], joints[1], joints[2], joints[3], joints[4], joints[5],
        1, user=0, tool=0, a=a, v=v
    )


def _offset_pose(pose, dz):
    return [pose[0], pose[1], pose[2] + dz, pose[3], pose[4], pose[5]]

def _parse_workspace(text):
    parts = [float(v) for v in text.split(",")]
    if len(parts) != 6:
        raise ValueError("--workspace must be xmin,xmax,ymin,ymax,zmin,zmax")
    return {
        "xmin": parts[0], "xmax": parts[1],
        "ymin": parts[2], "ymax": parts[3],
        "zmin": parts[4], "zmax": parts[5],
    }


def _in_workspace(pose, ws):
    x, y, z = pose[0], pose[1], pose[2]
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
    parser = argparse.ArgumentParser(description="Pick and place using IK.")
    parser.add_argument("--ip", default="192.168.5.1", help="Robot IP address")
    parser.add_argument("--speed", type=int, default=20, help="Speed ratio (0-100)")
    parser.add_argument("--a", type=int, default=10, help="Acceleration ratio (0-100)")
    parser.add_argument("--approach", type=float, default=50.0, help="Approach height (mm)")
    parser.add_argument("--dwell", type=float, default=0.3, help="Gripper dwell time (sec)")
    parser.add_argument("--enable", action="store_true", help="Enable robot before motion")
    parser.add_argument("--execute", action="store_true", help="Actually move the robot")
    parser.add_argument("--yes", action="store_true", help="Skip execute confirmation prompt")
    parser.add_argument("--workspace", default="100,500,-400,400,50,500",
                        help="Workspace bounds mm: xmin,xmax,ymin,ymax,zmin,zmax")
    args = parser.parse_args()
    args.dry_run = not _require_execute(args)
    ws = _parse_workspace(args.workspace)

    dash = DobotApiDashboard(args.ip, 29999)
    feedback = DobotApiFeedBack(args.ip, 30004)
    ik_solver = DobotGeometricIK()

    if args.enable:
        dash.ClearError()
        time.sleep(0.3)
        dash.EnableRobot()
        time.sleep(0.5)

    current_pose = _get_current_pose(dash)
    print(f"현재 TCP: {current_pose}")

    pick_pose = _prompt_pose("Pick", default_pose=None)
    place_pose = _prompt_pose("Place", default_pose=None)
    if not _in_workspace(pick_pose, ws) or not _in_workspace(place_pose, ws):
        raise ValueError(f"Pose out of workspace bounds: {args.workspace}")

    tool_channel = int(input("ToolDO 채널(기본=1): ").strip() or "1")
    close_value = int(input("그립 닫기 값(기본=1): ").strip() or "1")
    open_value = int(input("그립 열기 값(기본=0): ").strip() or "0")

    seq = [
        ("Approach pick", _offset_pose(pick_pose, args.approach), None),
        ("Descend pick", pick_pose, None),
        ("Close gripper", None, close_value),
        ("Lift", _offset_pose(pick_pose, args.approach), None),
        ("Approach place", _offset_pose(place_pose, args.approach), None),
        ("Descend place", place_pose, None),
        ("Open gripper", None, open_value),
        ("Lift", _offset_pose(place_pose, args.approach), None),
    ]

    for label, pose, tool_value in seq:
        if pose is not None:
            if not _in_workspace(pose, ws):
                print(f"[SKIP] {label} out of workspace: {pose}")
                continue
            joints = _pose_to_joints(ik_solver, pose)
            if not all(math.isfinite(j) for j in joints):
                print(f"[SKIP] {label} IK produced NaN/Inf.")
                continue
            print(f"{label}: joints={', '.join(f'{j:.2f}' for j in joints)}")
            if not args.dry_run:
                resp = _move_joints(dash, joints, args.a, args.speed)
                if "Not Tcp" in resp:
                    print(f"[WARN] Not TCP mode: {resp}")
                    break
                _wait_for_stop(feedback, timeout=10.0)
        if tool_value is not None and not args.dry_run:
            dash.ToolDOInstant(tool_channel, tool_value)
            time.sleep(args.dwell)


if __name__ == "__main__":
    main()
