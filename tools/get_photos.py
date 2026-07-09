import argparse
import os
import re

import cv2
import numpy as np
import pyrealsense2 as rs


# ===================== 默认参数 =====================
# 棋盘格图片默认保存文件夹，用于后续 distortion_correction.py 做相机标定。
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SAVE_DIR = os.path.join(CURRENT_DIR, "checkerboard_grid/D457_1280_720" \
"")

# 默认彩色流分辨率和帧率；如果当前相机不支持，可通过命令行参数修改。
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_FPS = 30

WINDOW_NAME = "RealSense Checkerboard Capture"
IMAGE_EXT = ".jpg"
DEFAULT_PREVIEW_WIDTH = 1280
DEFAULT_PREVIEW_HEIGHT = 720


def imwrite_chinese_path(save_path, image):
    """支持中文路径保存图片。"""
    success, encoded_image = cv2.imencode(os.path.splitext(save_path)[1], image)
    if success:
        encoded_image.tofile(save_path)
    return success


def numeric_image_indices(folder):
    """读取保存目录中已有的数字命名图片编号，避免覆盖旧图片。"""
    indices = []
    if not os.path.isdir(folder):
        return indices

    for name in os.listdir(folder):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        if re.fullmatch(r"\d+", stem):
            indices.append(int(stem))
    return indices


def print_supported_color_profiles():
    """打印当前连接的 RealSense 相机支持的彩色流分辨率和帧率。"""
    ctx = rs.context()
    devices = ctx.query_devices()
    if len(devices) == 0:
        raise RuntimeError("未检测到 Intel RealSense 相机，请检查 USB 连接和驱动。")

    print("========== RealSense 设备信息 ==========")
    for device_index, device in enumerate(devices, start=1):
        device_name = device.get_info(rs.camera_info.name)
        serial = device.get_info(rs.camera_info.serial_number)
        print(f"设备 {device_index}: {device_name}, SN={serial}")

        profiles = []
        for sensor in device.query_sensors():
            sensor_name = sensor.get_info(rs.camera_info.name)
            for profile in sensor.get_stream_profiles():
                video_profile = profile.as_video_stream_profile()
                if profile.stream_type() != rs.stream.color:
                    continue
                profiles.append(
                    (
                        video_profile.width(),
                        video_profile.height(),
                        profile.fps(),
                        profile.format(),
                        sensor_name,
                    )
                )

        if not profiles:
            print("  未发现 color stream 配置。")
            continue

        profiles = sorted(set(profiles), key=lambda item: (item[0], item[1], item[2], str(item[3])))
        print("  支持的 color stream:")
        for width, height, fps, fmt, sensor_name in profiles:
            print(f"    {width}x{height} @ {fps} FPS, format={fmt}, sensor={sensor_name}")
    print("========================================")


def start_realsense(width, height, fps):
    """按指定分辨率和帧率启动 RealSense 彩色流。"""
    pipeline = rs.pipeline()
    config = rs.config()

    # 只启用彩色流，保存图像格式为 OpenCV 可直接处理的 BGR。
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)

    profile = pipeline.start(config)
    device_name = profile.get_device().get_info(rs.camera_info.name)
    print(f"相机初始化完成：{device_name}")
    print(f"当前采集配置：{width}x{height} @ {fps} FPS")
    print("按 s 保存当前图像，按 q 退出程序。")
    return pipeline, device_name


def draw_status(image, width, height, fps, saved_count, device_name):
    """在实时画面左上角显示当前分辨率、帧率和已保存数量。"""
    display = image.copy()
    text = f"{width}x{height} @ {fps} FPS | saved: {saved_count}"

    # 先画黑色背景条，再画白字，保证不同图像亮度下都能看清。
    cv2.rectangle(display, (8, 8), (520, 44), (0, 0, 0), -1)
    cv2.putText(
        display,
        text,
        (16, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    device_text = str(device_name)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.75
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(device_text, font, font_scale, thickness)
    x1 = max(8, display.shape[1] - text_width - 24)
    y1 = 8
    x2 = display.shape[1] - 8
    y2 = y1 + text_height + baseline + 16
    cv2.rectangle(display, (x1 - 8, y1), (x2, y2), (0, 0, 0), -1)
    cv2.putText(
        display,
        device_text,
        (x1, y1 + text_height + 6),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )
    return display


def resize_to_window_keep_ratio(image, window_name, fallback_width, fallback_height):
    """Resize preview to fit the current window while preserving image aspect ratio."""
    target_width = fallback_width
    target_height = fallback_height

    if hasattr(cv2, "getWindowImageRect"):
        try:
            _, _, win_width, win_height = cv2.getWindowImageRect(window_name)
            if win_width > 0 and win_height > 0:
                target_width = win_width
                target_height = win_height
        except cv2.error:
            pass

    src_height, src_width = image.shape[:2]
    scale = min(target_width / src_width, target_height / src_height)
    preview_width = max(1, int(src_width * scale))
    preview_height = max(1, int(src_height * scale))

    resized = cv2.resize(image, (preview_width, preview_height), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((target_height, target_width, 3), dtype=image.dtype)
    x0 = (target_width - preview_width) // 2
    y0 = (target_height - preview_height) // 2
    canvas[y0:y0 + preview_height, x0:x0 + preview_width] = resized
    return canvas


def capture_loop(pipeline, save_dir, width, height, fps, device_name):
    """显示实时图像，按 s 保存，按 q 退出。"""
    os.makedirs(save_dir, exist_ok=True)
    saved_count = len(numeric_image_indices(save_dir))
    next_index = max(numeric_image_indices(save_dir) or [0]) + 1
    window_flags = cv2.WINDOW_NORMAL
    if hasattr(cv2, "WINDOW_KEEPRATIO"):
        window_flags |= cv2.WINDOW_KEEPRATIO
    cv2.namedWindow(WINDOW_NAME, window_flags)
    cv2.resizeWindow(WINDOW_NAME, DEFAULT_PREVIEW_WIDTH, DEFAULT_PREVIEW_HEIGHT)

    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            print("未获取到彩色图像帧，继续等待...")
            continue

        color_image = np.asanyarray(color_frame.get_data())
        display_image = draw_status(color_image, width, height, fps, saved_count, device_name)
        display_image = resize_to_window_keep_ratio(
            display_image,
            WINDOW_NAME,
            DEFAULT_PREVIEW_WIDTH,
            DEFAULT_PREVIEW_HEIGHT
        )
        cv2.imshow(WINDOW_NAME, display_image)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            save_path = os.path.join(save_dir, f"{next_index}{IMAGE_EXT}")
            if imwrite_chinese_path(save_path, color_image):
                saved_count += 1
                print(f"已保存第 {saved_count} 张图像：{save_path}")
                next_index += 1
            else:
                print(f"图像保存失败：{save_path}")
        elif key == ord("q"):
            print("用户按下 q，结束采集。")
            break


def parse_args():
    parser = argparse.ArgumentParser(description="Intel RealSense 棋盘格图像采集工具")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH, help="彩色图像宽度")
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT, help="彩色图像高度")
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="彩色图像帧率")
    parser.add_argument("--save-dir", default=DEFAULT_SAVE_DIR, help="图像保存文件夹")
    return parser.parse_args()


def main():
    args = parse_args()

    pipeline = None
    try:
        print_supported_color_profiles()
        pipeline, device_name = start_realsense(args.width, args.height, args.fps)
        capture_loop(pipeline, args.save_dir, args.width, args.height, args.fps, device_name)
    except Exception as exc:
        print(f"程序异常：{exc}")
        print("如果提示 Couldn't resolve requests，请从上方支持列表中选择相机支持的分辨率和帧率。")
    finally:
        if pipeline is not None:
            pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
