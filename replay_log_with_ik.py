"""
IK-based log replay using DobotGeometricIK.

IK reference: https://github.com/zahid58/Inverse-Kinematics-6-DOF-Python-With-Visualizer
"""

import argparse
import csv
import math
import os
import time

from dobot_api import DobotApiDashboard, DobotApiFeedBack
from kinematics import DobotGeometricIK


def _load_pose_log(path, sample_skip=1):
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            if sample_skip > 1 and (idx % sample_skip) != 0:
                continue
            rows.append({
                "x": float(row["x"]),
                "y": float(row["y"]),
                "z": float(row["z"]),
                "rx": float(row["rx"]),
                "ry": float(row["ry"]),
                "rz": float(row["rz"]),
                "tooldo1": int(row.get("tooldo1", 0)),
                "tooldo2": int(row.get("tooldo2", 0)),
            })
    if not rows:
        raise RuntimeError("No rows loaded from CSV.")
    return rows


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


def _prompt_int(prompt, default, min_value=None, max_value=None):
    while True:
        raw = input(f"{prompt} (Enter={default}): ").strip()
        if raw == "":
            value = default
        else:
            try:
                value = int(raw)
            except ValueError:
                print("숫자를 입력하세요.")
                continue
        if min_value is not None and value < min_value:
            print(f"{min_value} 이상으로 입력하세요.")
            continue
        if max_value is not None and value > max_value:
            print(f"{max_value} 이하로 입력하세요.")
            continue
        return value


def _prompt_float(prompt, default, min_value=None, max_value=None):
    while True:
        raw = input(f"{prompt} (Enter={default}): ").strip()
        if raw == "":
            value = default
        else:
            try:
                value = float(raw)
            except ValueError:
                print("숫자를 입력하세요.")
                continue
        if min_value is not None and value < min_value:
            print(f"{min_value} 이상으로 입력하세요.")
            continue
        if max_value is not None and value > max_value:
            print(f"{max_value} 이하로 입력하세요.")
            continue
        return value


def _select_log_file():
    log_dir = "logs"
    if not os.path.isdir(log_dir):
        raise RuntimeError(f"로그 폴더가 없습니다: {log_dir}")
    files = [f for f in os.listdir(log_dir) if f.endswith(".csv")]
    files.sort(reverse=True)
    if not files:
        raise RuntimeError("로그 CSV 파일이 없습니다.")

    print("\n사용 가능한 로그 파일:")
    for i, name in enumerate(files, start=1):
        print(f"  {i}. {name}")
    while True:
        choice = input("파일 번호를 입력하세요: ").strip()
        if choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(files):
                return os.path.join(log_dir, files[idx])
        print("올바른 번호를 입력하세요.")

def _parse_workspace(text):
    parts = [float(v) for v in text.split(",")]
    if len(parts) != 6:
        raise ValueError("--workspace must be xmin,xmax,ymin,ymax,zmin,zmax")
    return {
        "xmin": parts[0], "xmax": parts[1],
        "ymin": parts[2], "ymax": parts[3],
        "zmin": parts[4], "zmax": parts[5],
    }


def _in_workspace(row, ws):
    x, y, z = row["x"], row["y"], row["z"]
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
    parser = argparse.ArgumentParser(description="Replay log using IK from poses.")
    parser.add_argument("--file", help="CSV log file path")
    parser.add_argument("--ip", default="192.168.5.1", help="Robot IP address")
    parser.add_argument("--speed", type=int, default=20, help="Speed ratio (0-100)")
    parser.add_argument("--a", type=int, default=10, help="Acceleration ratio (0-100)")
    parser.add_argument("--skip", type=int, default=1, help="Sample skip (1 = all)")
    parser.add_argument("--delay", type=float, default=0.1, help="Extra delay (sec)")
    parser.add_argument("--enable", action="store_true", help="Enable robot before replay")
    parser.add_argument("--execute", action="store_true", help="Actually move the robot")
    parser.add_argument("--yes", action="store_true", help="Skip execute confirmation prompt")
    parser.add_argument("--workspace", default="100,500,-400,400,50,500",
                        help="Workspace bounds mm: xmin,xmax,ymin,ymax,zmin,zmax")
    parser.add_argument("--max-joint-step", type=float, default=20.0,
                        help="Max joint step (deg) between samples")
    args = parser.parse_args()
    args.dry_run = not _require_execute(args)
    ws = _parse_workspace(args.workspace)

    if not args.file:
        print("\n[자동 설정 모드]")
        args.file = _select_log_file()
        args.speed = _prompt_int("속도 비율(0-100)", args.speed, 1, 100)
        args.a = _prompt_int("가속도 비율(0-100)", args.a, 1, 100)
        args.skip = _prompt_int("샘플 건너뛰기(1-20)", args.skip, 1, 20)
        args.delay = _prompt_float("추가 딜레이(초)", args.delay, 0.0, 5.0)
        enable = input("Enable 할까요? (y/n, Enter=y): ").strip().lower()
        args.enable = (enable == "" or enable == "y")

    rows = _load_pose_log(args.file, sample_skip=args.skip)
    ik_solver = DobotGeometricIK()

    dash = DobotApiDashboard(args.ip, 29999)
    feedback = DobotApiFeedBack(args.ip, 30004)

    if args.enable:
        dash.ClearError()
        time.sleep(0.3)
        dash.EnableRobot()
        time.sleep(0.5)

    print(f"Loaded {len(rows)} pose points for IK replay.")

    prev_joints = None
    for idx, row in enumerate(rows, start=1):
        if not _in_workspace(row, ws):
            print(f"[SKIP {idx}] Out of workspace: x/y/z={row['x']},{row['y']},{row['z']}")
            continue
        target_pos = [row["x"] / 1000.0, row["y"] / 1000.0, row["z"] / 1000.0]
        target_rpy = [math.radians(row["rx"]), math.radians(row["ry"]), math.radians(row["rz"])]

        try:
            joints = ik_solver.calculate_joints(target_pos, target_rpy)
        except Exception as e:
            print(f"[SKIP {idx}] IK failed: {e}")
            continue
        if not all(math.isfinite(j) for j in joints):
            print(f"[SKIP {idx}] IK produced NaN/Inf.")
            continue
        if prev_joints is not None:
            max_step = max(abs(j - p) for j, p in zip(joints, prev_joints))
            if max_step > args.max_joint_step:
                print(f"[SKIP {idx}] Joint step too large: {max_step:.2f} deg")
                continue

        print(f"[{idx}/{len(rows)}] joints={', '.join(f'{j:.3f}' for j in joints)}")
        if args.dry_run:
            prev_joints = joints
            continue

        resp = dash.MovJ(
            joints[0], joints[1], joints[2], joints[3], joints[4], joints[5],
            1, user=0, tool=0, a=args.a, v=args.speed
        )
        if "Not Tcp" in resp:
            print(f"[WARN] Not TCP mode: {resp}")
            break

        _wait_for_stop(feedback, timeout=10.0)

        dash.ToolDOInstant(1, row["tooldo1"])
        dash.ToolDOInstant(2, row["tooldo2"])

        time.sleep(args.delay)
        prev_joints = joints


if __name__ == "__main__":
    main()
