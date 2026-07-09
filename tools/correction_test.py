import os
import cv2
import numpy as np


# ===================== 路径配置 =====================
# 标定参数文件，也就是之前保存的 camera_calib_params.npz
CALIB_FILE = r"camera_calib_params.npz"

# 需要矫正的原图文件夹
INPUT_DIR = r"source_photos"

# 矫正后图片保存文件夹
OUTPUT_DIR = r"camera_calib_photos"

# 是否裁剪黑边
# True：裁剪黑边，画面会变小
# False：不裁剪，保留原始图像尺寸，边缘可能有黑边
CROP_BLACK_EDGE = False

# alpha 参数
# alpha=0：尽量去黑边，但是视野会变小
# alpha=1：保留完整视野，但是边缘可能有黑边
ALPHA = 1.0


IMG_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]


def imread_chinese_path(img_path):
    data = np.fromfile(img_path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


def imwrite_chinese_path(save_path, img):
    ext = os.path.splitext(save_path)[1]
    ok, encoded_img = cv2.imencode(ext, img)
    if ok:
        encoded_img.tofile(save_path)
    return ok


def get_image_files(folder):
    files = []
    for name in os.listdir(folder):
        ext = os.path.splitext(name)[1].lower()
        if ext in IMG_EXTS:
            files.append(os.path.join(folder, name))
    return files


def load_calib_npz(calib_file):
    data = np.load(calib_file)

    camera_matrix = data["camera_matrix"]
    dist_coeffs = data["dist_coeffs"]

    if "image_size" in data:
        image_size = tuple(data["image_size"])
    else:
        image_size = None

    return camera_matrix, dist_coeffs, image_size


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(CALIB_FILE):
        print("标定文件不存在：", CALIB_FILE)
        return

    image_files = get_image_files(INPUT_DIR)

    if len(image_files) == 0:
        print("输入文件夹没有图片：", INPUT_DIR)
        return

    camera_matrix, dist_coeffs, calib_image_size = load_calib_npz(CALIB_FILE)

    print("========== 已读取标定参数 ==========")
    print("camera_matrix:")
    print(camera_matrix)
    print()
    print("dist_coeffs:")
    print(dist_coeffs)
    print()
    print("calib_image_size:", calib_image_size)
    print()

    # 用第一张图确认当前图片尺寸
    first_img = imread_chinese_path(image_files[0])
    if first_img is None:
        print("第一张图片读取失败。")
        return

    h, w = first_img.shape[:2]
    current_image_size = (w, h)

    print("当前待矫正图片尺寸：", current_image_size)

    if calib_image_size is not None:
        calib_w, calib_h = int(calib_image_size[0]), int(calib_image_size[1])
        if (calib_w, calib_h) != current_image_size:
            print()
            print("警告：标定图片尺寸和当前图片尺寸不一致！")
            print("标定尺寸：", (calib_w, calib_h))
            print("当前尺寸：", current_image_size)
            print("建议使用和标定时相同分辨率的图片，否则矫正结果可能不准。")
            print()

    # 计算新的相机矩阵
    new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
        camera_matrix,
        dist_coeffs,
        current_image_size,
        ALPHA,
        current_image_size
    )

    x, y, rw, rh = roi

    print("new_camera_matrix:")
    print(new_camera_matrix)
    print()
    print("roi:", roi)
    print()

    # 提前生成映射表，提高批量处理速度
    map1, map2 = cv2.initUndistortRectifyMap(
        camera_matrix,
        dist_coeffs,
        None,
        new_camera_matrix,
        current_image_size,
        cv2.CV_16SC2
    )

    print("开始批量畸变矫正...")

    for idx, img_path in enumerate(image_files, 1):
        img = imread_chinese_path(img_path)

        if img is None:
            print("[读取失败]", img_path)
            continue

        ih, iw = img.shape[:2]

        if (iw, ih) != current_image_size:
            print("[跳过] 图片尺寸不一致：", os.path.basename(img_path), (iw, ih))
            continue

        undistorted = cv2.remap(
            img,
            map1,
            map2,
            interpolation=cv2.INTER_LINEAR
        )

        if CROP_BLACK_EDGE and rw > 0 and rh > 0:
            undistorted = undistorted[y:y + rh, x:x + rw]

        name = os.path.basename(img_path)
        save_path = os.path.join(OUTPUT_DIR, "undistorted_" + name)

        imwrite_chinese_path(save_path, undistorted)

        print(f"[{idx}/{len(image_files)}] 已矫正：{name}")

    print()
    print("全部矫正完成。")
    print("输出路径：", OUTPUT_DIR)


if __name__ == "__main__":
    main()