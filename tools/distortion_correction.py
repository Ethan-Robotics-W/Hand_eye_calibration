import os
import cv2
import numpy as np


# ===================== 路径配置 =====================
# 棋盘格图片文件夹
INPUT_DIR = r"checkerboard_grid/D457_1280_720"

# 畸变矫正后图片保存文件夹
OUTPUT_DIR = r"camera_calib_photos"

# 标定参数保存路径
PARAM_SAVE_PATH = r"D457_camera_calib_params_1280_720.txt"


# ===================== 棋盘格参数 =====================
# 注意：这里填的是“内角点数量”，不是方格数量
# 11 x 7 个方格，对应 10 x 6 个内角点
CHECKERBOARD = (17, 17)

# 每个方格真实边长，单位 mm
SQUARE_SIZE_MM = 25.0


# ===================== 图片格式 =====================
IMG_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]


def imread_chinese_path(img_path):
    """
    支持中文路径读取图片
    """
    data = np.fromfile(img_path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


def imwrite_chinese_path(save_path, img):
    """
    支持中文路径保存图片
    """
    ext = os.path.splitext(save_path)[1]
    success, encoded_img = cv2.imencode(ext, img)
    if success:
        encoded_img.tofile(save_path)
    return success


def get_image_files(folder):
    """
    获取文件夹下所有图片
    """
    files = []
    for name in os.listdir(folder):
        ext = os.path.splitext(name)[1].lower()
        if ext in IMG_EXTS:
            files.append(os.path.join(folder, name))
    return files


def save_calib_params_txt(save_path, rms_error, camera_matrix, dist_coeffs,
                          image_size, checkerboard, square_size_mm):
    """
    Save calibration parameters as a readable txt file.
    """
    with open(save_path, "w", encoding="utf-8") as file:
        file.write("# Camera calibration parameters\n")
        file.write(f"rms_error: {rms_error:.12g}\n")
        file.write(f"image_size: {int(image_size[0])} {int(image_size[1])}\n")
        file.write(f"checkerboard_inner_corners: {checkerboard[0]} {checkerboard[1]}\n")
        file.write(f"square_size_mm: {square_size_mm:.12g}\n")
        file.write("\n")

        file.write("camera_matrix:\n")
        np.savetxt(file, camera_matrix, fmt="%.12g")
        file.write("\n")

        file.write("dist_coeffs:\n")
        np.savetxt(file, dist_coeffs.reshape(1, -1), fmt="%.12g")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    image_files = get_image_files(INPUT_DIR)

    if len(image_files) == 0:
        print("未找到图片，请检查 INPUT_DIR 路径。")
        return

    print(f"找到图片数量：{len(image_files)}")

    # ===================== 准备棋盘格世界坐标 =====================
    # 例如 10 x 6 内角点，每个点的真实坐标为：
    # (0,0,0), (25,0,0), (50,0,0) ...
    objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)

    objp[:, :2] = np.mgrid[
        0:CHECKERBOARD[0],
        0:CHECKERBOARD[1]
    ].T.reshape(-1, 2)

    objp *= SQUARE_SIZE_MM

    # 世界坐标点
    objpoints = []

    # 图像坐标点
    imgpoints = []

    image_size = None

    # 亚像素优化参数
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001
    )

    # ===================== 查找棋盘格角点 =====================
    for img_path in image_files:
        img = imread_chinese_path(img_path)

        if img is None:
            print(f"读取失败：{img_path}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if image_size is None:
            image_size = gray.shape[::-1]

        # 查找棋盘格角点
        ret, corners = cv2.findChessboardCorners(
            gray,
            CHECKERBOARD,
            cv2.CALIB_CB_ADAPTIVE_THRESH +
            cv2.CALIB_CB_NORMALIZE_IMAGE +
            cv2.CALIB_CB_FAST_CHECK
        )

        name = os.path.basename(img_path)

        if ret:
            # 亚像素角点优化
            corners_subpix = cv2.cornerSubPix(
                gray,
                corners,
                (11, 11),
                (-1, -1),
                criteria
            )

            objpoints.append(objp)
            imgpoints.append(corners_subpix)

            # 保存角点检测效果图
            vis = img.copy()
            cv2.drawChessboardCorners(vis, CHECKERBOARD, corners_subpix, ret)

            save_path = os.path.join(OUTPUT_DIR, "corners_" + name)
            imwrite_chinese_path(save_path, vis)

            print(f"[成功] 检测到棋盘格角点：{name}")
        else:
            print(f"[失败] 未检测到棋盘格角点：{name}")

    if len(objpoints) < 5:
        print()
        print("有效棋盘格图片数量太少，建议至少 10 张以上。")
        print(f"当前有效数量：{len(objpoints)}")
        return

    print()
    print("开始相机标定...")

    # ===================== 相机标定 =====================
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        objpoints,
        imgpoints,
        image_size,
        None,
        None
    )

    print()
    print("========== 标定完成 ==========")
    print(f"重投影误差 RMS：{ret}")
    print()
    print("相机内参 camera_matrix：")
    print(camera_matrix)
    print()
    print("畸变参数 dist_coeffs：")
    print(dist_coeffs)

    # 保存标定参数
    save_calib_params_txt(
        PARAM_SAVE_PATH,
        ret,
        camera_matrix,
        dist_coeffs,
        image_size,
        CHECKERBOARD,
        SQUARE_SIZE_MM
    )

    print()
    print(f"标定参数已保存：{PARAM_SAVE_PATH}")

    # ===================== 计算优化后的新相机矩阵 =====================
    new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
        camera_matrix,
        dist_coeffs,
        image_size,
        alpha=1,
        newImgSize=image_size
    )

    x, y, w, h = roi

    # ===================== 批量畸变矫正 =====================
    print()
    print("开始批量畸变矫正...")

    undistort_dir = os.path.join(OUTPUT_DIR, "undistorted")
    os.makedirs(undistort_dir, exist_ok=True)

    for img_path in image_files:
        img = imread_chinese_path(img_path)

        if img is None:
            continue

        undistorted = cv2.undistort(
            img,
            camera_matrix,
            dist_coeffs,
            None,
            new_camera_matrix
        )

        # 如果不想裁剪，注释掉下面这一段
        # 裁剪后可以去掉黑边，但视野会小一点
        if w > 0 and h > 0:
            undistorted_crop = undistorted[y:y + h, x:x + w]
        else:
            undistorted_crop = undistorted

        name = os.path.basename(img_path)
        save_path = os.path.join(undistort_dir, "undistorted_" + name)

        imwrite_chinese_path(save_path, undistorted_crop)

    print()
    print("畸变矫正完成。")
    print(f"矫正图片保存路径：{undistort_dir}")


if __name__ == "__main__":
    main()
