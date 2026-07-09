# coding=utf-8
"""
眼在手上手眼标定计算脚本。

本脚本读取 TJ_collect_data.py 采集的数据：
    TJ_hand_eye_calibration/eye_hand_data/data*/N.jpg
    
    TJ_hand_eye_calibration/eye_hand_data/data*/data*.txt

并计算相机坐标系相对于机械臂末端坐标系的旋转和平移，结果保存到：
    TJ_hand_eye_calibration/calibration
"""
import argparse
import logging
import os
import re
import sys

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R


np.set_printoptions(precision=8, suppress=True)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
ROBOT_ARM_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from SDK_PYTHON.fx_kine import Marvin_Kine

EYE_HAND_DATA_DIR = os.path.join(CURRENT_DIR, "eye_hand_data")
CALIBRATION_DIR = os.path.join(CURRENT_DIR, "calibration")
ROBOT_TOOL_POSE_CSV = os.path.join(CALIBRATION_DIR, "RobotToolPose.csv")
HAND_EYE_MATRIX_CSV = os.path.join(CALIBRATION_DIR, "HandEyeMatrix.csv")
RESULT_YAML = os.path.join(CALIBRATION_DIR, "hand_eye_result.yaml")
ARM_INDEX = 0

# 固定相机内参区：
# 请将这里替换为当前 RealSense D457 在 1280x720 彩色流下的真实内参。
# fx/fy/cx/cy 保持为 0 时，程序会主动报错，避免使用无效内参得到错误标定结果。
# 注意相机型号 不同相机内参不同，请自行查询。 同一相机的不同分辨率下内参也不同，请使用当前分辨率下的内参。
FIXED_CAMERA_MATRIX = np.array(
    [
        [900.1771927, 0.0, 637.956131881],
        [0.0, 900.936760487, 378.310219746],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
FIXED_DIST_COEFFS = np.array([0.113923570153, -0.333474238892, 0.000997430085298, 0.000118223980444, 0.269380337985], dtype=np.float64)

# TJ_collect_data.py 保存的是 SDK FK 原始矩阵，SDK 平移通常为 mm；
# solvePnP 中棋盘格尺寸使用 m，因此这里把机械臂平移统一换算为 m。
ROBOT_TRANSLATION_SCALE = 0.001
# 标定板尺寸  在实际标定时，请根据实际情况修改   若使用ChAruCo 需要修改标定板识别代码
DEFAULT_CHECKERBOARD = {
    "XX": 17,
    "YY": 17,
    "L": 0.025,
}

logger = logging.getLogger("tj_compute_in_hand")
logging.basicConfig(format="%(asctime)s [%(levelname)s] %(message)s", level=logging.INFO)


def find_latest_data_folder(base_dir=EYE_HAND_DATA_DIR):
    """在 eye_hand_data 下查找最新的、同时包含同名关节角 txt 和图片的数据目录。"""
    if not os.path.isdir(base_dir):
        raise FileNotFoundError(f"数据目录不存在: {base_dir}")

    data_folders = []
    for name in os.listdir(base_dir):
        path = os.path.join(base_dir, name)
        if not os.path.isdir(path):
            continue
        joints_path = default_joints_file_path(path)
        manual_joints_path = os.path.join(path, "joint_angle_data.txt")
        has_joint_file = os.path.exists(joints_path) or os.path.exists(manual_joints_path)
        has_images = any(file_name.lower().endswith(".jpg") for file_name in os.listdir(path))
        if has_joint_file and has_images:
            data_folders.append(path)

    if not data_folders:
        raise FileNotFoundError(f"未在 {base_dir} 下找到包含同名关节角 txt 和 jpg 图片的数据目录")

    return max(data_folders, key=os.path.getmtime)


def resolve_data_dir(data_dir=None):
    """确定本次用于计算的采集数据目录。"""
    if data_dir:
        abs_path = os.path.abspath(data_dir)
    else:
        abs_path = find_latest_data_folder()

    if not os.path.isdir(abs_path):
        raise FileNotFoundError(f"采集数据目录不存在: {abs_path}")

    return abs_path


def default_joints_file_path(data_dir):
    """默认关节角文件为采集目录中的同名 txt，例如 data20260623/data20260623.txt。"""
    folder_name = os.path.basename(os.path.normpath(data_dir))
    return os.path.join(data_dir, f"{folder_name}.txt")


def resolve_joints_file(data_dir, joints_file=None):
    """确定本次用于 FK 的关节角文件，可通过命令行参数覆盖。"""
    if joints_file:
        abs_path = os.path.abspath(joints_file)
    else:
        abs_path = default_joints_file_path(data_dir)
        if not os.path.exists(abs_path):
            manual_path = os.path.join(data_dir, "joint_angle_data.txt")
            if os.path.exists(manual_path):
                abs_path = manual_path

    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"关节角文件不存在: {abs_path}")
    return abs_path


def resolve_kine_config():
    """固定使用项目根目录下的 ccs_m3_2_0510.MvKDCfg 运动学配置文件。"""
    config_path = os.path.join(PROJECT_ROOT, "ccs_m3_2_0510.MvKDCfg")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"运动学配置文件不存在: {config_path}")
    return config_path


def init_kinematics():
    """初始化运动学 SDK，用于把关节角正解为末端 TCP 4x4 矩阵。"""
    kine = Marvin_Kine()
    config = resolve_kine_config()
    logger.info("load kinematics config: %s", config)

    ini_result = kine.load_config(arm_type=ARM_INDEX, config_path=config)
    if not ini_result:
        raise RuntimeError("运动学配置导入失败")

    ok = kine.initial_kine(
        robot_type=ini_result["TYPE"][ARM_INDEX],
        dh=ini_result["DH"][ARM_INDEX],
        pnva=ini_result["PNVA"][ARM_INDEX],
        j67=ini_result["BD"][ARM_INDEX],
    )
    if not ok:
        raise RuntimeError("运动学初始化失败")

    return kine


def resolve_config_path(config_path=None):
    """查找棋盘格配置文件；优先使用 TJ 目录配置，其次兼容原 hand_eye_calibration 配置。"""
    if config_path:
        abs_path = os.path.abspath(config_path)
        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"棋盘格配置文件不存在: {abs_path}")
        return abs_path

    candidates = [
        os.path.join(CURRENT_DIR, "config.yaml"),
        os.path.join(ROBOT_ARM_ROOT, "hand_eye_calibration", "config.yaml"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path

    return None


def load_checkerboard_config(config_path=None):
    """读取棋盘格参数，缺少配置文件时使用与原 compute_in_hand.py 一致的默认值。"""
    config = resolve_config_path(config_path)
    if not config:
        logger.warning("未找到 config.yaml，使用默认棋盘格参数: %s", DEFAULT_CHECKERBOARD)
        return DEFAULT_CHECKERBOARD["XX"], DEFAULT_CHECKERBOARD["YY"], DEFAULT_CHECKERBOARD["L"], None

    with open(config, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}

    checkerboard = data.get("checkerboard_args", {})
    xx = checkerboard.get("XX", DEFAULT_CHECKERBOARD["XX"])
    yy = checkerboard.get("YY", DEFAULT_CHECKERBOARD["YY"])
    square_size = checkerboard.get("L", DEFAULT_CHECKERBOARD["L"])
    logger.info("读取棋盘格配置: %s, XX=%s YY=%s L=%s", config, xx, yy, square_size)

    return int(xx), int(yy), float(square_size), config


def build_object_points(xx, yy, square_size):
    """生成标定板角点在标定板坐标系下的三维坐标，单位为米。"""
    objp = np.zeros((xx * yy, 3), np.float32)
    objp[:, :2] = np.mgrid[0:xx, 0:yy].T.reshape(-1, 2)
    return square_size * objp


def numeric_jpg_files(data_dir):
    """读取按 1.jpg、2.jpg 命名的采集图片，并按编号排序。"""
    image_files = []
    for file_name in os.listdir(data_dir):
        stem, ext = os.path.splitext(file_name)
        if ext.lower() != ".jpg":
            continue
        try:
            image_index = int(stem)
        except ValueError:
            logger.warning("跳过非数字命名图片: %s", file_name)
            continue
        image_files.append((image_index, os.path.join(data_dir, file_name)))

    image_files.sort(key=lambda item: item[0])
    if not image_files:
        raise FileNotFoundError(f"未在数据目录中找到 jpg 图片: {data_dir}")

    return image_files


def collect_checkerboard_points(data_dir, xx, yy, square_size):
    """从图片中提取棋盘格角点，返回 3D-2D 点对和成功识别的图片编号。"""
    criteria = (cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 30, 0.001)
    objp = build_object_points(xx, yy, square_size)

    obj_points = []
    img_points = []
    image_indices = []
    image_size = None

    for image_index, image_file in numeric_jpg_files(data_dir):
        logger.info("读取图片: %s", image_file)
        image = cv2.imread(image_file)
        if image is None:
            logger.warning("图片读取失败，跳过: %s", image_file)
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image_size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, (xx, yy), None)
        if not ok:
            logger.warning("未识别到棋盘格角点，跳过: %s", image_file)
            continue

        corners2 = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
        obj_points.append(objp)
        img_points.append(corners2)
        image_indices.append(image_index)

    if len(img_points) < 3:
        raise RuntimeError(f"成功识别棋盘格的图片数量不足: {len(img_points)}，至少需要 3 张")

    logger.info("成功识别棋盘格图片数量: %s, 图片编号: %s", len(img_points), image_indices)
    return obj_points, img_points, image_size, image_indices


def get_fixed_camera_intrinsics(image_size):
    """返回写死的相机内参，并检查内参是否已经替换为真实值。"""
    camera_matrix = FIXED_CAMERA_MATRIX.astype(np.float64).copy()
    dist_coeffs = FIXED_DIST_COEFFS.astype(np.float64).reshape(-1, 1).copy()

    invalid_intrinsics = (
        camera_matrix[0, 0] <= 0
        or camera_matrix[1, 1] <= 0
        or camera_matrix[0, 2] <= 0
        or camera_matrix[1, 2] <= 0
    )
    if invalid_intrinsics:
        width, height = image_size
        raise RuntimeError(
            "FIXED_CAMERA_MATRIX 仍是占位值。请先在 TJ_compute_in_hand.py 中写入 "
            f"RealSense D457 当前彩色流 {width}x{height} 的真实 fx/fy/cx/cy 和畸变参数。"
        )

    return camera_matrix, dist_coeffs


def estimate_checkerboard_poses(obj_points, img_points, camera_matrix, dist_coeffs):
    """使用固定相机内参，通过 solvePnP 求每张图片中棋盘格相对于相机的位姿。"""
    rvecs = []
    tvecs = []

    for index, (objp, corners) in enumerate(zip(obj_points, img_points), start=1):
        ok, rvec, tvec = cv2.solvePnP(
            objp.astype(np.float64),
            corners.astype(np.float64),
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            raise RuntimeError(f"第 {index} 组棋盘格 solvePnP 失败")
        rvecs.append(rvec)
        tvecs.append(tvec)

    return rvecs, tvecs


def load_joint_rows(joints_file):
    """读取关节角 txt；每一行对应同编号图片的一组 7 轴关节角，单位为度。"""
    joint_rows = []
    with open(joints_file, "r", encoding="utf-8-sig") as file:
        for line_no, raw_line in enumerate(file, start=1):
            line = raw_line.split("#", 1)[0].split("//", 1)[0].strip().strip("[]()")
            if not line:
                continue

            parts = [part for part in re.split(r"[\s,，]+", line) if part]
            if len(parts) != 7:
                raise ValueError(
                    f"{joints_file} 第 {line_no} 行应包含 7 个关节角，实际为 {len(parts)} 个: {raw_line.rstrip()}"
                )

            try:
                joint_rows.append([float(part) for part in parts])
            except ValueError as exc:
                raise ValueError(f"{joints_file} 第 {line_no} 行存在非数字关节角: {raw_line.rstrip()}") from exc

    if not joint_rows:
        raise ValueError(f"{joints_file} 中没有可用的关节角数据")

    logger.info("从关节角文件读取到 %s 组关节角: %s", len(joint_rows), joints_file)
    return joint_rows


def load_robot_tool_poses_from_joints(joints_file, detected_image_indices):
    """读取关节角文件并通过 FK 生成机械臂末端相对于基座的位姿列表。"""
    os.makedirs(CALIBRATION_DIR, exist_ok=True)
    r_tool = []
    t_tool = []
    tool_matrices = []
    joint_rows = load_joint_rows(joints_file)
    kine = init_kinematics()

    for image_index in detected_image_indices:
        row_index = image_index - 1
        if row_index < 0 or row_index >= len(joint_rows):
            raise IndexError(
                f"图片 {image_index}.jpg 没有对应的关节角行。"
                f"关节角文件共有 {len(joint_rows)} 行: {joints_file}"
            )

        joints = joint_rows[row_index]
        tool_matrix = np.asarray(kine.fk(joints=joints), dtype=np.float64)
        if tool_matrix.shape != (4, 4):
            raise RuntimeError(f"图片 {image_index}.jpg 对应关节角 FK 矩阵尺寸错误: shape={tool_matrix.shape}")

        matrix_for_calib = tool_matrix.copy()
        matrix_for_calib[:3, 3] *= ROBOT_TRANSLATION_SCALE
        r_tool.append(matrix_for_calib[0:3, 0:3])
        t_tool.append(matrix_for_calib[0:3, 3].reshape(3, 1))
        tool_matrices.append(matrix_for_calib)
        logger.info("图片 %s.jpg 对应关节角(deg): %s", image_index, [round(value, 6) for value in joints])

    # 生成一份兼容原流程查看习惯的 4 x (4N) CSV；内容由关节角 FK 计算得到。
    np.savetxt(ROBOT_TOOL_POSE_CSV, np.hstack(tool_matrices), delimiter=",", fmt="%.10f")

    return r_tool, t_tool


def save_calibration_result(
    rotation_matrix,
    translation_vector,
    camera_matrix,
    dist_coeffs,
    data_dir,
    config_path,
    joints_file,
    detected_image_indices,
):
    """保存手眼标定结果，包括 4x4 变换矩阵、YAML 结果和中间机械臂位姿矩阵。"""
    os.makedirs(CALIBRATION_DIR, exist_ok=True)

    hand_eye_matrix = np.eye(4)
    hand_eye_matrix[:3, :3] = rotation_matrix
    hand_eye_matrix[:3, 3] = translation_vector.reshape(3)
    np.savetxt(HAND_EYE_MATRIX_CSV, hand_eye_matrix, delimiter=",")

    quaternion = R.from_matrix(rotation_matrix).as_quat()
    result = {
        "description": "camera pose relative to robot tool for eye-in-hand calibration",
        "method": "cv2.CALIB_HAND_EYE_TSAI",
        "pose_source": "joint_file_fk",
        "data_dir": data_dir,
        "config_path": config_path,
        "joints_file": joints_file,
        "sample_count": len(detected_image_indices),
        "image_indices": detected_image_indices,
        "robot_translation_scale": ROBOT_TRANSLATION_SCALE,
        "rotation_matrix": rotation_matrix.tolist(),
        "translation_vector": translation_vector.reshape(3).tolist(),
        "quaternion_xyzw": quaternion.tolist(),
        "hand_eye_matrix": hand_eye_matrix.tolist(),
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeffs": dist_coeffs.reshape(-1).tolist(),
        "robot_tool_pose_csv": ROBOT_TOOL_POSE_CSV,
        "hand_eye_matrix_csv": HAND_EYE_MATRIX_CSV,
    }

    with open(RESULT_YAML, "w", encoding="utf-8") as file:
        yaml.safe_dump(result, file, allow_unicode=True, sort_keys=False)

    return result


def compute_hand_eye(data_dir=None, config_path=None, joints_file=None):
    """执行眼在手上标定计算，返回旋转矩阵、平移向量和结果字典。"""
    data_dir = resolve_data_dir(data_dir)
    joints_file = resolve_joints_file(data_dir, joints_file)
    xx, yy, square_size, used_config = load_checkerboard_config(config_path)

    obj_points, img_points, image_size, image_indices = collect_checkerboard_points(
        data_dir, xx, yy, square_size
    )

    # 使用固定内参，不再从手眼图片重新 calibrateCamera，避免样本不足时内参漂移。
    camera_matrix, dist_coeffs = get_fixed_camera_intrinsics(image_size)
    rvecs, tvecs = estimate_checkerboard_poses(
        obj_points, img_points, camera_matrix, dist_coeffs
    )

    # 读取采集目录同名关节角 txt，并通过 FK 计算机械臂末端位姿；
    # 只取棋盘格识别成功图片对应的关节角行。
    r_tool, t_tool = load_robot_tool_poses_from_joints(joints_file, image_indices)

    rotation_matrix, translation_vector = cv2.calibrateHandEye(
        r_tool,
        t_tool,
        rvecs,
        tvecs,
        cv2.CALIB_HAND_EYE_TSAI,
    )

    result = save_calibration_result(
        rotation_matrix,
        translation_vector,
        camera_matrix,
        dist_coeffs,
        data_dir,
        used_config,
        joints_file,
        image_indices,
    )

    return rotation_matrix, translation_vector, result


def parse_args():
    parser = argparse.ArgumentParser(description="天机机械臂眼在手上手眼标定计算")
    parser.add_argument(
        "--data-dir",
        help="采集数据目录。默认使用 TJ_hand_eye_calibration/eye_hand_data 下最新数据目录。",
    )
    parser.add_argument(
        "--config",
        help="棋盘格 config.yaml 路径。默认优先使用 TJ 目录配置，其次使用原 hand_eye_calibration 配置。",
    )
    parser.add_argument(
        "--joints-file",
        help="关节角 txt 文件路径。默认读取采集目录中的同名 txt，例如 data20260623/data20260623.txt。",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    rotation_matrix, translation_vector, result = compute_hand_eye(
        data_dir=args.data_dir,
        config_path=args.config,
        joints_file=args.joints_file,
    )
    quaternion = result["quaternion_xyzw"]

    logger.info("旋转矩阵:\n%s", rotation_matrix)
    logger.info("平移向量:\n%s", translation_vector)
    logger.info("四元数 [x, y, z, w]:\n%s", quaternion)
    logger.info("标定结果已保存: %s", RESULT_YAML)
    logger.info("手眼齐次矩阵已保存: %s", HAND_EYE_MATRIX_CSV)
    logger.info("机械臂末端位姿矩阵已保存: %s", ROBOT_TOOL_POSE_CSV)


if __name__ == "__main__":
    main()
