# coding=utf-8
"""
将 TJ_collect_data.py 采集到的机械臂末端位姿转换为齐次变换矩阵。

输入文件 poses.txt 每一行保存一组位姿：
    x,y,z,rx,ry,rz

其中 TJ_collect_data.py 已经把 x/y/z 保存为米，把 rx/ry/rz 保存为弧度。
本脚本会把每一组位姿转换成 4x4 齐次变换矩阵，并按照原版
hand_eye_calibration/save_poses.py 的格式横向拼接保存到 RobotToolPose.csv。
"""
import argparse
import csv
import os

import numpy as np


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# TJ_collect_data.py 默认把每次采集的数据保存到当前目录下的 eye_hand_data。
EYE_HAND_DATA_DIR = os.path.join(CURRENT_DIR, "eye_hand_data")
# TJ_compute_in_hand.py 后续默认可从该位置读取机械臂末端位姿矩阵。
DEFAULT_OUTPUT_FILE = os.path.join(CURRENT_DIR, "RobotToolPose.csv")


def euler_angles_to_rotation_matrix(rx, ry, rz):
    """将绕 X/Y/Z 轴的欧拉角转换为旋转矩阵，角度单位要求为弧度。"""
    # 分别构造绕 X、Y、Z 轴旋转的基础旋转矩阵。
    Rx = np.array(
        [
            [1, 0, 0],
            [0, np.cos(rx), -np.sin(rx)],
            [0, np.sin(rx), np.cos(rx)],
        ]
    )

    Ry = np.array(
        [
            [np.cos(ry), 0, np.sin(ry)],
            [0, 1, 0],
            [-np.sin(ry), 0, np.cos(ry)],
        ]
    )

    Rz = np.array(
        [
            [np.cos(rz), -np.sin(rz), 0],
            [np.sin(rz), np.cos(rz), 0],
            [0, 0, 1],
        ]
    )

    # 与原 save_poses.py 保持一致，旋转顺序为 Rz @ Ry @ Rx。
    return Rz @ Ry @ Rx


def pose_to_homogeneous_matrix(pose):
    """将一行 x,y,z,rx,ry,rz 位姿转换为 4x4 齐次变换矩阵。"""
    if len(pose) != 6:
        raise ValueError(f"pose must contain 6 values, got {len(pose)}: {pose}")

    x, y, z, rx, ry, rz = pose
    R = euler_angles_to_rotation_matrix(rx, ry, rz)
    t = np.array([x, y, z]).reshape(3, 1)

    # 齐次矩阵形式：
    # [ R  t ]
    # [ 0  1 ]
    H = np.eye(4)
    H[:3, :3] = R
    H[:3, 3] = t[:, 0]

    return H


def save_matrices_to_csv(matrices, file_name):
    """将多组 4x4 矩阵横向拼接后保存到 CSV 文件。"""
    if not matrices:
        raise ValueError("no pose matrix to save")

    rows, cols = matrices[0].shape
    # N 个 4x4 矩阵会被保存成一个 4 x (4N) 的大矩阵。
    # 第 i 组位姿矩阵占用 CSV 中的第 4*i 到 4*i+3 列。
    combined_matrix = np.zeros((rows, cols * len(matrices)))

    for i, matrix in enumerate(matrices):
        combined_matrix[:, i * cols : (i + 1) * cols] = matrix

    with open(file_name, "w", newline="", encoding="utf-8") as csvfile:
        csv_writer = csv.writer(csvfile)
        for row in combined_matrix:
            csv_writer.writerow(row)

    return file_name


def read_poses(filepath):
    """读取 poses.txt，并解析为 [[x, y, z, rx, ry, rz], ...]。"""
    poses = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            # poses.txt 由 TJ_collect_data.py 写入，每行应当正好有 6 个逗号分隔数值。
            values = [float(value.strip()) for value in line.split(",") if value.strip()]
            if len(values) != 6:
                raise ValueError(f"{filepath}:{line_no} must contain 6 values: {line}")
            poses.append(values)

    if not poses:
        raise ValueError(f"no valid pose found in {filepath}")

    return poses


def find_latest_data_folder(base_dir=EYE_HAND_DATA_DIR):
    """在 eye_hand_data 下查找最新的、包含 poses.txt 的采集数据目录。"""
    if not os.path.isdir(base_dir):
        raise FileNotFoundError(f"eye_hand_data folder does not exist: {base_dir}")

    data_folders = []
    for name in os.listdir(base_dir):
        path = os.path.join(base_dir, name)
        poses_path = os.path.join(path, "poses.txt")
        if os.path.isdir(path) and os.path.exists(poses_path):
            data_folders.append(path)

    if not data_folders:
        raise FileNotFoundError(f"no data folder with poses.txt found in {base_dir}")

    return max(data_folders, key=os.path.getmtime)


def resolve_poses_path(filepath=None, data_dir=None):
    """确定要读取的 poses.txt 路径。"""
    if filepath:
        # 优先使用用户显式指定的 poses.txt。
        poses_path = os.path.abspath(filepath)
    elif data_dir:
        # 如果指定的是某次采集的数据目录，则读取该目录下的 poses.txt。
        poses_path = os.path.join(os.path.abspath(data_dir), "poses.txt")
    else:
        # 默认读取 eye_hand_data 下最新一组采集数据。
        poses_path = os.path.join(find_latest_data_folder(), "poses.txt")

    if not os.path.exists(poses_path):
        raise FileNotFoundError(f"poses.txt does not exist: {poses_path}")

    return poses_path


def poses_main(filepath=None, output_file=DEFAULT_OUTPUT_FILE):
    """对外主入口：读取 poses.txt，转换矩阵，并生成 RobotToolPose.csv。"""
    poses_path = resolve_poses_path(filepath=filepath)
    poses = read_poses(poses_path)
    matrices = [pose_to_homogeneous_matrix(pose) for pose in poses]
    return save_matrices_to_csv(matrices, output_file)


def parse_args():
    """解析命令行参数，方便单独运行本脚本做位姿转换。"""
    parser = argparse.ArgumentParser(
        description="Convert TJ hand-eye poses.txt to RobotToolPose.csv"
    )
    parser.add_argument(
        "--poses",
        help="Path to poses.txt. If omitted, the latest eye_hand_data folder is used.",
    )
    parser.add_argument(
        "--data-dir",
        help="Path to one data folder under eye_hand_data. The script reads poses.txt in it.",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_FILE,
        help="Output CSV path. Default: TJ_hand_eye_calibration/RobotToolPose.csv",
    )
    return parser.parse_args()


def main():
    """命令行入口。"""
    args = parse_args()
    poses_path = resolve_poses_path(filepath=args.poses, data_dir=args.data_dir)
    output_path = poses_main(filepath=poses_path, output_file=os.path.abspath(args.output))
    print(f"poses: {poses_path}")
    print(f"output: {output_path}")


if __name__ == "__main__":
    main()
