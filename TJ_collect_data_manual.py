# coding=utf-8
import argparse
import logging
import os
import re
import sys
import time
from datetime import datetime

import cv2
import numpy as np
import pyrealsense2 as rs


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from SDK_PYTHON.fx_robot import Marvin_Robot, DCSS


ARM = "A"  # 只采集左臂 A 的反馈关节角
ARM_INDEX = 0
DEFAULT_ROBOT_IP = "192.168.1.190"
DEFAULT_VEL_RATIO = 10
DEFAULT_ACC_RATIO = 10
DEFAULT_COLOR_WIDTH = 1280
DEFAULT_COLOR_HEIGHT = 720
DEFAULT_COLOR_FPS = 30
WINDOW_NAME = "TJ_Manual_HandEye_Capture"
JOINT_FILE_NAME = "joint_angle_data.txt"
IMAGE_EXT = ".jpg"

logging.basicConfig(format="%(asctime)s [%(levelname)s] %(message)s", level=logging.INFO)
logger = logging.getLogger("tj_collect_data_manual")


def popup_message(title, message):
    """弹出提示窗口；没有图形界面时退化为日志输出。"""
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        messagebox.showinfo(title, message)
        root.destroy()
    except Exception:
        logger.error("%s: %s", title, message)


def create_output_folder():
    """创建本次手动采集的数据目录，避免覆盖历史结果。"""
    base_dir = os.path.join(CURRENT_DIR, "eye_hand_data")
    os.makedirs(base_dir, exist_ok=True)
    date_prefix = datetime.now().strftime("manual_%Y%m%d")
    folder_index = 1
    while True:
        folder_name = f"{date_prefix}_{folder_index}"
        output_dir = os.path.join(base_dir, folder_name)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=False)
            break
        folder_index += 1
    logger.info("create data folder: %s", output_dir)
    return output_dir


def subscribe_latest(robot, dcss, retries=5, interval=0.05):
    """多次订阅最新状态，减少偶发通信抖动带来的空返回。"""
    for _ in range(retries):
        sub_data = robot.subscribe(dcss)
        if sub_data:
            return sub_data
        time.sleep(interval)
    return None


def check_udp_channel(robot, dcss):
    """通过 frame_serial 是否刷新，确认机械臂实时数据通道正常。"""
    frame_update = None
    refreshed = False
    for _ in range(10):
        sub_data = subscribe_latest(robot, dcss, retries=1)
        if not sub_data:
            time.sleep(0.05)
            continue
        frame_serial = sub_data["outputs"][ARM_INDEX]["frame_serial"]
        logger.info("connect frame: %s", frame_serial)
        if frame_serial != 0 and frame_serial != frame_update:
            refreshed = True
            frame_update = frame_serial
        time.sleep(0.05)
    if not refreshed:
        raise RuntimeError("UDP 数据通道未刷新，请检查网络、机械臂状态或控制器连接")
    logger.info("UDP 数据通道连接成功")


def clear_errors(robot, dcss):
    """连接后先清除机械臂和伺服错误，保证后续只做读取。"""
    logger.info("checking robot and servo errors")
    robot.check_error_and_clear(dcss)
    time.sleep(0.3)

    sub_data = subscribe_latest(robot, dcss)
    if not sub_data:
        raise RuntimeError("清错后无法订阅机械臂状态")

    for arm_name, arm_index in (("A", 0), ("B", 1)):
        err_code = sub_data["states"][arm_index]["err_code"]
        cur_state = sub_data["states"][arm_index]["cur_state"]
        logger.info("arm %s state=%s err=%s", arm_name, cur_state, err_code)
        if err_code != 0 or cur_state == 100:
            raise RuntimeError(f"arm {arm_name} 仍存在错误，state={cur_state}, err={err_code}")


def init_robot(robot_ip):
    """完成机械臂连接、清错、UDP 检查和日志打开。"""
    dcss = DCSS()
    robot = Marvin_Robot()

    logger.info("connect robot: %s", robot_ip)
    if robot.connect(robot_ip) == 0:
        raise RuntimeError("机械臂连接失败，可能是端口被占用或 IP 不可达")

    clear_errors(robot, dcss)
    check_udp_channel(robot, dcss)

    robot.log_switch("1")
    robot.local_log_switch("1")
    logger.info("robot connected and ready")
    return robot, dcss


def start_realsense():
    """启动 RealSense 彩色流。"""
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, DEFAULT_COLOR_WIDTH, DEFAULT_COLOR_HEIGHT, rs.format.bgr8, DEFAULT_COLOR_FPS)

    try:
        profile = pipeline.start(config)
        device_name = profile.get_device().get_info(rs.camera_info.name)
        logger.info("RealSense started: %s", device_name)
    except Exception as exc:
        popup_message("提示", f"RealSense 相机连接异常: {exc}")
        raise

    return pipeline


def get_current_joints(robot, dcss):
    """读取当前机械臂 A 的 7 轴关节角反馈。"""
    sub_data = subscribe_latest(robot, dcss)
    if not sub_data:
        raise RuntimeError("无法订阅机械臂实时状态")

    err_code = sub_data["states"][ARM_INDEX]["err_code"]
    cur_state = sub_data["states"][ARM_INDEX]["cur_state"]
    if err_code != 0:
        raise RuntimeError(f"机械臂 A 当前存在错误码: {err_code}")
    if cur_state == 100:
        raise RuntimeError("机械臂 A 当前处于错误状态")

    joints = sub_data["outputs"][ARM_INDEX]["fb_joint_pos"]
    if len(joints) != 7:
        raise RuntimeError(f"关节角数量异常: {joints}")
    return joints


def save_sample(output_dir, index, image, joints):
    """保存一张 RGB 图和对应的一行关节角到同一目录。"""
    image_path = os.path.join(output_dir, f"{index}{IMAGE_EXT}")
    joints_path = os.path.join(output_dir, JOINT_FILE_NAME)

    if not cv2.imwrite(image_path, image):
        raise RuntimeError(f"图像保存失败: {image_path}")

    with open(joints_path, "a", encoding="utf-8") as f:
        f.write(",".join(f"{value:.10f}" for value in joints) + "\n")

    return image_path, joints_path


def draw_overlay(image, sample_count, output_dir):
    """在预览画面上叠加采集计数和目录信息。"""
    display = image.copy()
    lines = [
        f"samples: {sample_count}",
        f"dir: {os.path.basename(output_dir)}",
    ]

    x = 10
    y = 30
    box_h = 34 * len(lines) + 10
    cv2.rectangle(display, (8, 8), (430, 8 + box_h), (0, 0, 0), -1)
    for line in lines:
        cv2.putText(display, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        y += 34
    return display


def fit_image_with_letterbox(image, target_width, target_height):
    """等比例缩放图像，并用黑边补齐到目标窗口尺寸。"""
    if target_width <= 0 or target_height <= 0:
        return image

    src_height, src_width = image.shape[:2]
    if src_width <= 0 or src_height <= 0:
        return image

    scale = min(target_width / src_width, target_height / src_height)
    new_width = max(1, int(round(src_width * scale)))
    new_height = max(1, int(round(src_height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_width, new_height), interpolation=interpolation)

    canvas = np.zeros((target_height, target_width, image.shape[2]), dtype=image.dtype)
    offset_x = (target_width - new_width) // 2
    offset_y = (target_height - new_height) // 2
    canvas[offset_y:offset_y + new_height, offset_x:offset_x + new_width] = resized
    return canvas


def run_capture_loop(robot, dcss, output_dir):
    """主采集循环：按 s 保存，按 q 退出。"""
    pipeline = start_realsense()
    sample_count = 0
    joint_file = os.path.join(output_dir, JOINT_FILE_NAME)

    logger.info("按 s 保存当前图像和关节角，按 q 退出。")
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, DEFAULT_COLOR_WIDTH, DEFAULT_COLOR_HEIGHT)

    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())
            # 预览只用于显示，不影响保存到磁盘的原始 RGB 帧。
            preview = draw_overlay(color_image, sample_count, output_dir)
            try:
                _, _, window_width, window_height = cv2.getWindowImageRect(WINDOW_NAME)
            except Exception:
                window_width, window_height = DEFAULT_COLOR_WIDTH, DEFAULT_COLOR_HEIGHT
            preview = fit_image_with_letterbox(preview, window_width, window_height)
            cv2.imshow(WINDOW_NAME, preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                logger.info("user requested quit")
                break

            if key == ord("s"):
                joints = get_current_joints(robot, dcss)
                sample_count += 1
                image_path, joints_path = save_sample(output_dir, sample_count, color_image, joints)
                logger.info("saved sample %s", sample_count)
                logger.info("image: %s", image_path)
                logger.info("joint file: %s", joints_path)
                logger.info("joint(deg): %s", [round(v, 6) for v in joints])

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        logger.info("camera released")
        logger.info("joint file: %s", joint_file)


def release_robot(robot):
    """程序退出时释放机械臂连接。"""
    if not robot:
        return
    try:
        robot.release_robot()
        logger.info("robot released")
    except Exception as exc:
        logger.warning("release robot failed: %s", exc)


def parse_args():
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="TJ eye-in-hand manual data capture")
    parser.add_argument("--robot-ip", default=DEFAULT_ROBOT_IP)
    return parser.parse_args()


def main():
    """程序入口。"""
    args = parse_args()
    output_dir = create_output_folder()
    robot = None
    try:
        robot, dcss = init_robot(args.robot_ip)
        run_capture_loop(robot, dcss, output_dir)
    except KeyboardInterrupt:
        logger.info("user interrupted")
    except Exception as exc:
        logger.error("program failed: %s", exc)
        popup_message("提示", str(exc))
        raise
    finally:
        release_robot(robot)


if __name__ == "__main__":
    main()
