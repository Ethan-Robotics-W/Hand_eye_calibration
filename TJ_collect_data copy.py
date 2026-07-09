# coding=utf-8
import argparse
import logging
import math
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np
import pyrealsense2 as rs


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
# 将项目根目录加入 sys.path，保证脚本可直接运行并导入 SDK_PYTHON。
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from SDK_PYTHON.fx_kine import Marvin_Kine
from SDK_PYTHON.fx_robot import DCSS, Marvin_Robot

# 本代码用于在关节拖动模式下进行机械臂位姿数据采集和图像采集，考虑到关节拖动模式下机械臂末端位姿不准确，故弃用


ARM = "A"
ARM_INDEX = 0
DEFAULT_ROBOT_IP = "192.168.1.190"
DEFAULT_VEL_RATIO = 20
DEFAULT_ACC_RATIO = 20
CAMERA_WINDOW = "TJ_HandEye_Capture"
# 所有手眼标定采集数据固定保存到脚本同级 eye_hand_data 目录。
EYE_HAND_DATA_DIR = os.path.join(CURRENT_DIR, "eye_hand_data")
ROBOT_MATRIX_DIRNAME = "robot_matrices"


logging.basicConfig(format="%(asctime)s [%(levelname)s] %(message)s", level=logging.INFO)
logger = logging.getLogger("tj_collect_data")


def create_folder_with_date():
    """创建本次采集的数据目录，目录名按日期递增避免覆盖旧数据。"""
    base_dir = EYE_HAND_DATA_DIR
    today = datetime.now().strftime("%Y%m%d")
    os.makedirs(base_dir, exist_ok=True)

    base_folder_name = os.path.join(base_dir, f"data{today}")
    index = 0
    folder_path = base_folder_name
    # 同一天多次采集时，依次生成 dataYYYYMMDD01、dataYYYYMMDD02 等目录。
    while os.path.exists(folder_path):
        index += 1
        folder_path = f"{base_folder_name}{str(index).zfill(2)}"

    os.makedirs(folder_path)
    logger.info("create folder %s", folder_path)
    return folder_path


def popup_message(title, message):
    """弹窗提示；无图形环境时退化为日志输出。"""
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


def resolve_kine_config():
    """固定使用项目根目录下的 ccs_m3_2_0510.MvKDCfg运动学配置文件。"""
    config_path = os.path.join(PROJECT_ROOT, "ccs_m3_2_0510.MvKDCfg")    # 配置文件路径固定，M3机械臂动力学参数文件是ccs_m3_2_0510.MvKDCfg文件，请勿修改。
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"运动学配置文件不存在: {config_path}")
    return config_path


def init_kinematics():
    """初始化运动学 SDK，用于后续把当前关节角正解为末端 TCP 位姿。"""
    kine = Marvin_Kine()
    config = resolve_kine_config()
    logger.info("load kinematics config: %s", config)

    # arm_type=0 对应左臂/机械臂 A。
    ini_result = kine.load_config(arm_type=ARM_INDEX, config_path=config)
    if not ini_result:
        raise RuntimeError("运动学配置导入失败")

    # load_config 会返回双臂参数，这里只取机械臂 A 对应的 TYPE/DH/PNVA/BD。
    ok = kine.initial_kine(
        robot_type=ini_result["TYPE"][ARM_INDEX],
        dh=ini_result["DH"][ARM_INDEX],
        pnva=ini_result["PNVA"][ARM_INDEX],
        j67=ini_result["BD"][ARM_INDEX],
    )
    if not ok:
        raise RuntimeError("运动学初始化失败")

    return kine


def subscribe_latest(robot, dcss, retries=5, interval=0.05):
    """订阅机器人实时状态，失败时短暂重试，降低偶发通信抖动影响。"""
    sub_data = None
    for _ in range(retries):
        sub_data = robot.subscribe(dcss)
        if sub_data:
            return sub_data
        time.sleep(interval)
    return sub_data


def check_udp_channel(robot, dcss):
    """通过 frame_serial 是否持续刷新判断 UDP 实时数据通道是否正常。"""
    motion_tag = 0
    frame_update = None

    for _ in range(10):
        sub_data = subscribe_latest(robot, dcss, retries=1)
        if not sub_data:
            time.sleep(0.05)
            continue

        frame_serial = sub_data["outputs"][ARM_INDEX]["frame_serial"]
        logger.info("connect frame: %s", frame_serial)
        if frame_serial != 0 and frame_serial != frame_update:
            motion_tag += 1
            frame_update = frame_serial
        time.sleep(0.05)

    if motion_tag <= 0:
        raise RuntimeError("UDP 数据通道未刷新，请检查网络、防火墙或机器人状态")

    logger.info("UDP 数据通道连接成功")


def clear_errors(robot, dcss):
    """检查机械臂和伺服错误；发现错误时调用 SDK 清错接口。"""
    logger.info("检查机械臂和伺服错误")
    robot.check_error_and_clear(dcss)
    time.sleep(0.3)

    sub_data = subscribe_latest(robot, dcss)
    if not sub_data:
        raise RuntimeError("清错后无法订阅机器人状态")

    for arm_name, arm_index in (("A", 0), ("B", 1)):
        err_code = sub_data["states"][arm_index]["err_code"]
        cur_state = sub_data["states"][arm_index]["cur_state"]
        logger.info("arm %s state=%s err=%s", arm_name, cur_state, err_code)
        if err_code != 0 or cur_state == 100:
            logger.warning("arm %s 存在错误，尝试清错", arm_name)
            robot.clear_set()
            robot.clear_error(arm_name)
            robot.send_cmd()
            time.sleep(0.5)


def init_robot(robot_ip, vel_ratio, acc_ratio):
    """连接机器人，完成清错、UDP 检查，并让机械臂 A 进入关节阻抗拖动模式。"""
    dcss = DCSS()
    robot = Marvin_Robot()    # 创建机器人接口实例 

    logger.info("connect robot: %s", robot_ip)
    if robot.connect(robot_ip) == 0:
        raise RuntimeError("机械臂连接失败，可能端口被占用或 IP 不可达")

    clear_errors(robot, dcss)
    check_udp_channel(robot, dcss)

    robot.log_switch("1")
    robot.local_log_switch("1")

    logger.info("设置机械臂 A 为关节阻抗模式，vel=%s%% acc=%s%%", vel_ratio, acc_ratio)
    # state=3 为扭矩模式；关节阻抗模式需要先进入扭矩模式。
    robot.clear_set()
    robot.set_state(arm=ARM, state=3)
    robot.set_vel_acc(arm=ARM, velRatio=vel_ratio, AccRatio=acc_ratio)
    robot.set_impedance_type(arm=ARM, type=1)
    robot.send_cmd()
    time.sleep(0.5)   # 休眠0.5秒，等待状态切换生效  注意：状态切换可能需要一定时间，过短的休眠可能导致后续检查状态时误判未切换成功

    logger.info("设置机械臂 A 为关节拖动模式")
    # dgType=1 表示关节空间拖动，便于手动移动机械臂到不同标定姿态。
    robot.clear_set()
    robot.set_drag_space(arm=ARM, dgType=1)
    robot.send_cmd()
    time.sleep(0.5)

    sub_data = subscribe_latest(robot, dcss)
    if not sub_data:
        raise RuntimeError("设置拖动模式后无法订阅机器人状态")

    cur_state = sub_data["states"][ARM_INDEX]["cur_state"]
    err_code = sub_data["states"][ARM_INDEX]["err_code"]
    imp_type = sub_data["inputs"][ARM_INDEX]["imp_type"]
    drag_type = sub_data["inputs"][ARM_INDEX]["drag_sp_type"]
    set_vel = sub_data["inputs"][ARM_INDEX]["joint_vel_ratio"]
    set_acc = sub_data["inputs"][ARM_INDEX]["joint_acc_ratio"]

    # 订阅最新状态反查设置是否真正生效，避免仅凭接口返回值误判。
    logger.info(
        "arm A state=%s err=%s imp_type=%s drag_sp_type=%s vel=%s acc=%s",
        cur_state,
        err_code,
        imp_type,
        drag_type,
        set_vel,
        set_acc,
    )

    if err_code != 0:
        raise RuntimeError(f"机械臂 A 存在错误码: {err_code}")
    if cur_state != 3:
        raise RuntimeError(f"机械臂 A 未进入扭矩/阻抗状态，当前状态: {cur_state}")
    if imp_type != 1:
        raise RuntimeError(f"机械臂 A 未进入关节阻抗模式，当前阻抗类型: {imp_type}")
    if drag_type != 1:
        raise RuntimeError(f"机械臂 A 未进入关节拖动模式，当前拖动类型: {drag_type}")

    logger.info("机械臂初始化和关节拖动模式设置成功")
    return robot, dcss


def get_current_tcp_pose(robot, dcss, kine):
    """读取当前关节角，并通过正运动学计算当前末端 TCP 位姿和原始 FK 矩阵。"""
    sub_data = subscribe_latest(robot, dcss)
    if not sub_data:
        raise RuntimeError("无法订阅当前机械臂状态")

    err_code = sub_data["states"][ARM_INDEX]["err_code"]
    if err_code != 0:
        raise RuntimeError(f"机械臂 A 当前错误码: {err_code}")

    joints = sub_data["outputs"][ARM_INDEX]["fb_joint_pos"]
    if len(joints) != 7:
        raise RuntimeError(f"当前关节角数量错误: {joints}")

    # SDK 订阅数据只直接提供关节角；末端笛卡尔位姿由 fx_kine.fk 正解得到。
    fk_mat = kine.fk(joints=joints)
    if not fk_mat:
        raise RuntimeError(f"正运动学计算失败，当前关节角: {joints}")

    xyzabc = kine.mat4x4_to_xyzabc(fk_mat)
    if not xyzabc:
        raise RuntimeError(f"4x4 位姿矩阵转 XYZABC 失败: {fk_mat}")

    # mat4x4_to_xyzabc 输出单位为 mm/deg；poses.txt 按手眼标定脚本习惯保存为 m/rad。
    pose = [     # 使用米为单位还是毫米？需要确认    换成米后精度是否会变
        xyzabc[0] / 1000.0,    
        xyzabc[1] / 1000.0,
        xyzabc[2] / 1000.0,
        math.radians(xyzabc[3]),
        math.radians(xyzabc[4]),
        math.radians(xyzabc[5]),
    ]

    return joints, xyzabc, pose, fk_mat


def save_sample(data_dir, count, image, pose, fk_mat):
    """保存一组标定数据：原始图像、人工查看位姿和原始 FK 4x4 矩阵一一对应。"""
    image_path = os.path.join(data_dir, f"{count}.jpg")
    poses_path = os.path.join(data_dir, "poses.txt")
    matrix_dir = os.path.join(data_dir, ROBOT_MATRIX_DIRNAME)
    matrix_path = os.path.join(matrix_dir, f"{count}.csv")

    # 先保存图像；若后续位姿写入失败，会删除该图片，避免图片和位姿错位。
    if not cv2.imwrite(image_path, image):
        raise RuntimeError(f"图像保存失败: {image_path}")

    try:
        os.makedirs(matrix_dir, exist_ok=True)
        with open(poses_path, "a+", encoding="utf-8") as f:
            f.write(",".join(f"{value:.10f}" for value in pose) + "\n")

        fk_matrix = np.asarray(fk_mat, dtype=np.float64)
        if fk_matrix.shape != (4, 4):
            raise RuntimeError(f"FK 矩阵尺寸错误: {fk_matrix.shape}")

        # 保存 SDK 正运动学直接输出的原始矩阵；平移单位保持 SDK 输出单位，计算脚本读取时统一换算。
        np.savetxt(matrix_path, fk_matrix, delimiter=",", fmt="%.10f")
    except Exception:
        for path in (image_path, matrix_path):
            try:
                os.remove(path)
            except OSError:
                pass
        raise

    return image_path, poses_path, matrix_path


def start_realsense():
    """启动 RealSense D457 彩色流。"""
    pipeline = rs.pipeline()
    config = rs.config()
    # D457 通过 RealSense SDK 使用普通 color stream 采集彩色图像。
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 60)

    try:
        profile = pipeline.start(config)
        device_name = profile.get_device().get_info(rs.camera_info.name)
        logger.info("RealSense 相机启动成功: %s", device_name)
    except Exception as exc:
        popup_message("提醒", f"RealSense D457 相机连接异常: {exc}")
        raise

    return pipeline


def collect_loop(robot, dcss, kine, data_dir, scale):
    """主采集循环：实时显示相机画面，按 s 保存图片和同步计算出的末端位姿。"""
    pipeline = start_realsense()
    count = 1

    logger.info("开始手眼标定采集。按 s 保存一组数据，按 q 或 ESC 退出。")

    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())
            # 显示窗口可以缩放，保存时仍使用 RealSense 输出的原始彩色帧。
            display_image = cv2.resize(
                color_image,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA,
            )
            cv2.imshow(CAMERA_WINDOW, display_image)

            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                logger.info("退出采集")
                break
            if key != ord("s"):
                continue

            try:
                # 按下 s 时才读取机器人状态，确保保存的图片和位姿对应同一次采样。
                joints, xyzabc, pose, fk_mat = get_current_tcp_pose(robot, dcss, kine)
                image_path, _, matrix_path = save_sample(data_dir, count, color_image, pose, fk_mat)
                logger.info("===采集第 %s 组数据成功===", count)
                logger.info("image: %s", image_path)
                logger.info("fk matrix: %s", matrix_path)
                logger.info("joint(deg): %s", [round(v, 4) for v in joints])
                logger.info("tcp XYZABC(mm/deg): %s", [round(v, 6) for v in xyzabc])
                logger.info("saved pose(m/rad): %s", [round(v, 10) for v in pose])
                count += 1
            except Exception as exc:
                logger.error("本次数据采集失败: %s", exc)
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


def shutdown_robot(robot):
    """拖动任务完成后，参考 demo 逻辑退出拖动、下使能并释放机器人内存。"""
    if not robot:
        return

    try:
        logger.info("拖动任务完成，退出拖动模式")
        robot.clear_set()
        robot.set_drag_space(arm=ARM, dgType=0)
        robot.send_cmd()
        time.sleep(0.5)
    except Exception as exc:
        logger.warning("退出拖动模式失败: %s", exc)

    try:
        logger.info("下使能")
        robot.clear_set()
        robot.set_state(arm=ARM, state=0)
        robot.send_cmd()
        time.sleep(0.5)
    except Exception as exc:
        logger.warning("下使能失败: %s", exc)

    try:
        logger.info("释放机器人内存")
        robot.release_robot()
    except Exception as exc:
        logger.warning("释放机器人连接失败: %s", exc)


def parse_args():
    """解析运行参数；数据目录和运动学配置文件固定，不从命令行覆盖。"""
    parser = argparse.ArgumentParser(description="天机机械臂 RealSense D457 手眼标定数据采集")
    parser.add_argument("--robot-ip", default=os.environ.get("TJ_ROBOT_IP", DEFAULT_ROBOT_IP))
    parser.add_argument("--vel", type=int, default=DEFAULT_VEL_RATIO, help="关节速度百分比")
    parser.add_argument("--acc", type=int, default=DEFAULT_ACC_RATIO, help="关节加速度百分比")
    parser.add_argument("--scale", type=float, default=2.0, help="显示图像缩放比例，保存始终使用原始帧")
    return parser.parse_args()


def main():
    args = parse_args()
    # 本次采集的图片和 poses.txt 都写入该日期目录。
    data_dir = create_folder_with_date()

    robot = None
    try:
        kine = init_kinematics()
        robot, dcss = init_robot(args.robot_ip, args.vel, args.acc)
        collect_loop(robot, dcss, kine, data_dir, args.scale)
    except KeyboardInterrupt:
        logger.info("用户中断采集")
    except Exception as exc:
        logger.error("程序异常: %s", exc)
        popup_message("提醒", str(exc))
        raise
    finally:
        shutdown_robot(robot)


if __name__ == "__main__":
    main()
