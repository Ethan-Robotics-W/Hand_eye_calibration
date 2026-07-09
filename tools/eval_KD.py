import argparse
import os
import re

import cv2
import numpy as np


# ===================== 默认路径配置 =====================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
HAND_EYE_DIR = os.path.dirname(CURRENT_DIR)

# 默认使用一批没有参与标定的棋盘格照片做评估。  
DEFAULT_IMAGE_DIR = os.path.join(CURRENT_DIR, "checkerboard_grid", "D457_1280_720")    # 评估图片路径

# 默认比较两组参数：RealSense 出厂参数 vs 棋盘格重新标定参数。
DEFAULT_PARAM_FILES = [
    os.path.join(HAND_EYE_DIR, "D457_camera_parameter.txt"),                           # RealSense出厂参数
    os.path.join(CURRENT_DIR, "parameters", "D457_camera_calib_params_1280_720.txt"),  # 自行标定参数
]

# 棋盘格内角点数量和方格边长，需要和评估图片中的棋盘格一致。
DEFAULT_CHECKERBOARD = (17, 17)
DEFAULT_SQUARE_SIZE_MM = 25.0

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def imread_chinese_path(image_path):
    """支持中文路径读取图片。"""
    data = np.fromfile(image_path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def get_image_files(image_dir):
    """读取图片目录中的图片文件。"""
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"图片目录不存在: {image_dir}")

    image_files = []
    for name in os.listdir(image_dir):
        if os.path.splitext(name)[1].lower() in IMG_EXTS:
            image_files.append(os.path.join(image_dir, name))

    image_files.sort()
    if not image_files:
        raise FileNotFoundError(f"图片目录中没有图片: {image_dir}")
    return image_files


def extract_numbers(text):
    """从一段文本中提取浮点数。"""
    return [float(value) for value in re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", text)]


def read_block_after_label(text, label, max_values):
    """读取 label 后面的若干数值，兼容 K:[...] 和 camera_matrix: 下一行矩阵两种格式。"""
    # 必须匹配行首标签，避免单字母 K/D 误匹配到普通英文单词中的字符。
    pattern = re.compile(rf"^\s*{re.escape(label)}\s*:", re.IGNORECASE | re.MULTILINE)
    match = pattern.search(text)
    if not match:
        return None

    numbers = extract_numbers(text[match.end():])
    if len(numbers) < max_values:
        return None
    return numbers[:max_values]


def load_camera_params(param_file):
    """读取相机 K 矩阵和 D 畸变参数，支持 RealSense/ROS 风格和自标定 txt 风格。"""
    if not os.path.exists(param_file):
        raise FileNotFoundError(f"参数文件不存在: {param_file}")

    with open(param_file, "r", encoding="utf-8-sig") as file:
        text = file.read()

    k_values = read_block_after_label(text, "camera_matrix", 9)
    if k_values is None:
        k_values = read_block_after_label(text, "K", 9)
    if k_values is None:
        raise ValueError(f"未在参数文件中找到 K/camera_matrix: {param_file}")

    d_values = read_block_after_label(text, "dist_coeffs", 5)
    if d_values is None:
        d_values = read_block_after_label(text, "D", 5)
    if d_values is None:
        raise ValueError(f"未在参数文件中找到 D/dist_coeffs: {param_file}")

    camera_matrix = np.asarray(k_values, dtype=np.float64).reshape(3, 3)
    dist_coeffs = np.asarray(d_values, dtype=np.float64).reshape(-1, 1)
    return camera_matrix, dist_coeffs


def build_object_points(checkerboard, square_size_mm):
    """生成棋盘格内角点三维坐标，单位使用 mm；重投影误差单位仍是像素。"""
    cols, rows = checkerboard
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= float(square_size_mm)
    return objp


def collect_corners(image_files, checkerboard):
    """对所有图片检测棋盘格角点，只保留成功检测的图片。"""
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001,
    )

    detected = []
    image_size = None
    for image_file in image_files:
        image = imread_chinese_path(image_file)
        if image is None:
            print(f"[读取失败] {image_file}")
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image_size is None:
            image_size = gray.shape[::-1]

        ok, corners = cv2.findChessboardCorners(
            gray,
            checkerboard,
            cv2.CALIB_CB_ADAPTIVE_THRESH
            + cv2.CALIB_CB_NORMALIZE_IMAGE
            + cv2.CALIB_CB_FAST_CHECK,
        )
        if not ok:
            print(f"[角点失败] {os.path.basename(image_file)}")
            continue

        corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        detected.append((image_file, corners2))

    if not detected:
        raise RuntimeError("没有任何图片成功识别棋盘格角点，无法评估 K/D。")

    return detected, image_size


def reprojection_error(objp, corners, camera_matrix, dist_coeffs):
    """对单张图片计算 solvePnP 后的平均/最大重投影误差。"""
    ok, rvec, tvec = cv2.solvePnP(
        objp.astype(np.float64),
        corners.astype(np.float64),
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        raise RuntimeError("solvePnP 失败")

    projected, _ = cv2.projectPoints(objp, rvec, tvec, camera_matrix, dist_coeffs)
    errors = np.linalg.norm(corners.reshape(-1, 2) - projected.reshape(-1, 2), axis=1)
    return float(np.mean(errors)), float(np.max(errors))


def evaluate_param_set(name, param_file, detected, objp):
    """评估一组 K/D 参数在同一批图片上的重投影误差。"""
    camera_matrix, dist_coeffs = load_camera_params(param_file)

    per_image = []
    all_mean_errors = []
    all_max_errors = []

    for image_file, corners in detected:
        try:
            mean_error, max_error = reprojection_error(objp, corners, camera_matrix, dist_coeffs)
        except Exception as exc:
            print(f"[{name}] {os.path.basename(image_file)} 评估失败: {exc}")
            continue

        per_image.append((os.path.basename(image_file), mean_error, max_error))
        all_mean_errors.append(mean_error)
        all_max_errors.append(max_error)

    if not per_image:
        raise RuntimeError(f"{name} 没有成功评估任何图片")

    return {
        "name": name,
        "param_file": param_file,
        "camera_matrix": camera_matrix,
        "dist_coeffs": dist_coeffs.reshape(-1),
        "per_image": per_image,
        "mean_px": float(np.mean(all_mean_errors)),
        "median_px": float(np.median(all_mean_errors)),
        "std_px": float(np.std(all_mean_errors)),
        "max_px": float(np.max(all_max_errors)),
    }


def parse_param_arg(value):
    """解析 name=path 或 path 参数。"""
    if "=" in value:
        name, path = value.split("=", 1)
        return name.strip(), path.strip()
    path = value.strip()
    return os.path.splitext(os.path.basename(path))[0], path


def print_result(result, show_details):
    """打印一组参数的评估结果。"""
    print()
    print(f"========== {result['name']} ==========")
    print(f"参数文件: {result['param_file']}")
    print(f"有效图片数量: {len(result['per_image'])}")
    print(f"平均重投影误差: {result['mean_px']:.6f} px")
    print(f"中位重投影误差: {result['median_px']:.6f} px")
    print(f"标准差: {result['std_px']:.6f} px")
    print(f"最大角点误差: {result['max_px']:.6f} px")

    if show_details:
        print()
        print("逐图误差:")
        for image_name, mean_error, max_error in result["per_image"]:
            print(f"  {image_name}: mean={mean_error:.6f} px, max={max_error:.6f} px")


def parse_args():
    parser = argparse.ArgumentParser(description="评估多组相机 K/D 参数的重投影误差")
    parser.add_argument("--image-dir", default=DEFAULT_IMAGE_DIR, help="棋盘格测试图片目录")
    parser.add_argument("--cols", type=int, default=DEFAULT_CHECKERBOARD[0], help="棋盘格内角点列数")
    parser.add_argument("--rows", type=int, default=DEFAULT_CHECKERBOARD[1], help="棋盘格内角点行数")
    parser.add_argument("--square-size-mm", type=float, default=DEFAULT_SQUARE_SIZE_MM, help="棋盘格方格边长，单位 mm")
    parser.add_argument(
        "--param",
        action="append",
        help="待评估参数文件，可重复传入。格式支持 name=path 或 path。不传则使用脚本默认两组参数。",
    )
    parser.add_argument("--details", action="store_true", help="打印每张图片的误差")
    return parser.parse_args()


def main():
    args = parse_args()
    checkerboard = (args.cols, args.rows)
    param_items = [parse_param_arg(value) for value in args.param] if args.param else [
        ("factory_1280_720", DEFAULT_PARAM_FILES[0]),
        ("calibrated_1280_720", DEFAULT_PARAM_FILES[1]),
    ]

    image_files = get_image_files(args.image_dir)
    print(f"测试图片目录: {args.image_dir}")
    print(f"图片数量: {len(image_files)}")
    print(f"棋盘格内角点: {checkerboard}, 方格边长: {args.square_size_mm} mm")

    detected, image_size = collect_corners(image_files, checkerboard)
    objp = build_object_points(checkerboard, args.square_size_mm)

    print(f"成功检测角点图片数量: {len(detected)}")
    print(f"图片尺寸: {image_size}")

    results = []
    for name, param_file in param_items:
        results.append(evaluate_param_set(name, param_file, detected, objp))

    results.sort(key=lambda item: item["mean_px"])
    for result in results:
        print_result(result, args.details)

    print()
    print("========== 排名 ==========")
    for index, result in enumerate(results, start=1):
        print(f"{index}. {result['name']}: mean={result['mean_px']:.6f} px, median={result['median_px']:.6f} px")

    print()
    print(f"建议优先使用平均重投影误差更小且逐图误差更稳定的一组参数: {results[0]['name']}")


if __name__ == "__main__":
    main()
