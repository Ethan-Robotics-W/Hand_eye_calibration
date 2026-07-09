# coding=utf-8
import argparse
import logging
import math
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
# 将项目根目录加入 sys.path，保证脚本可直接运行并导入 SDK_PYTHON。
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from SDK_PYTHON.fx_kine import Marvin_Kine
from SDK_PYTHON.fx_robot import DCSS, Marvin_Robot

# 本代码用于在位置模式下进行机械臂位姿数据采集和图像采集，
# 首先要采用上位机通过加点一点点调整机械臂末端位姿并记录关节角到eye_hand_data/position.txt文件中
# 本代码在位置模式下按顺序到达position.txt文件中的关节角度，到位后在满足关节角误差容忍度时记录下机械臂当前位姿和对应的图像
# 


ARM = "A"
ARM_INDEX = 0
DEFAULT_ROBOT_IP = "192.168.1.190"
DEFAULT_VEL_RATIO = 10   # 位置模式下建议使用较低的速度，确保运动平稳，降低振动对图像采集的影响；根据实际情况调整，过高可能导致机械臂震动过大，过低则采集效率较低。
DEFAULT_ACC_RATIO = 10   # 位置模式下建议使用较低的加速度，确保运动平稳，降低振动对图像采集的影响；根据实际情况调整，过高可能导致机械臂震动过大，过低则采集效率较低。
CAMERA_WINDOW = "TJ_HandEye_Capture"
# 所有手眼标定采集数据固定保存到脚本同级 eye_hand_data 目录。
EYE_HAND_DATA_DIR = os.path.join(CURRENT_DIR, "eye_hand_data")
POSITION_FILE = os.path.join(EYE_HAND_DATA_DIR, "position.txt")
ROBOT_MATRIX_DIRNAME = "robot_matrices"
JOINT_FILE_EXT = ".txt"
JOINT_REACHED_TOLERANCE = 0.05   # 机械臂关节到位误差，根据上位机数据进行调整
MOVE_TIMEOUT_SEC = 60.0
SETTLE_TIME_SEC = 5.0   # 这是机械臂运动到指定位置后的等待时间。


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
    """连接机器人，完成清错、UDP 检查，并让机械臂 A 进入位置模式。"""
    dcss = DCSS()
    robot = Marvin_Robot()    # 创建机器人接口实例 

    logger.info("connect robot: %s", robot_ip)
    if robot.connect(robot_ip) == 0:
        raise RuntimeError("机械臂连接失败，可能端口被占用或 IP 不可达")

    clear_errors(robot, dcss)
    check_udp_channel(robot, dcss)

    robot.log_switch("1")
    robot.local_log_switch("1")

    logger.info("初始化关节空间规划器")
    if not robot.pln_init(resolve_kine_config()):
        raise RuntimeError("关节空间规划器初始化失败")

    logger.info("设置机械臂 A 为位置模式，vel=%s%% acc=%s%%", vel_ratio, acc_ratio)
    # state=1 为位置模式；后续按 position.txt 中的关节角逐点规划运动。
    robot.clear_set()
    robot.set_state(arm=ARM, state=1)
    robot.set_vel_acc(arm=ARM, velRatio=vel_ratio, AccRatio=acc_ratio)
    robot.send_cmd()
    time.sleep(0.5)   # 休眠0.5秒，等待状态切换生效  注意：状态切换可能需要一定时间，过短的休眠可能导致后续检查状态时误判未切换成功

    sub_data = subscribe_latest(robot, dcss)
    if not sub_data:
        raise RuntimeError("设置位置模式后无法订阅机器人状态")

    cur_state = sub_data["states"][ARM_INDEX]["cur_state"]
    err_code = sub_data["states"][ARM_INDEX]["err_code"]
    set_vel = sub_data["inputs"][ARM_INDEX]["joint_vel_ratio"]
    set_acc = sub_data["inputs"][ARM_INDEX]["joint_acc_ratio"]

    # 订阅最新状态反查设置是否真正生效，避免仅凭接口返回值误判。
    logger.info(
        "arm A state=%s err=%s vel=%s acc=%s",
        cur_state,
        err_code,
        set_vel,
        set_acc,
    )

    if err_code != 0:
        raise RuntimeError(f"机械臂 A 存在错误码: {err_code}")
    if cur_state != 1:
        raise RuntimeError(f"机械臂 A 未进入位置模式，当前状态: {cur_state}")

    logger.info("机械臂初始化和位置模式设置成功")
    return robot, dcss


def load_position_targets(position_path):
    """读取 position.txt 中的目标关节角；每一行必须包含 7 个关节角度，单位为度。"""
    if not os.path.exists(position_path):
        raise FileNotFoundError(f"目标关节角文件不存在: {position_path}")

    targets = []
    with open(position_path, "r", encoding="utf-8-sig") as f:
        for line_no, raw_line in enumerate(f, start=1):
            # 支持空格、英文逗号、中文逗号分隔；支持用 # 或 // 写行内注释。
            line = raw_line.split("#", 1)[0].split("//", 1)[0].strip().strip("[]()")
            if not line:
                continue

            parts = [part for part in re.split(r"[\s,，]+", line) if part]
            if len(parts) != 7:
                raise ValueError(
                    f"{position_path} 第 {line_no} 行应包含 7 个关节角，实际为 {len(parts)} 个: {raw_line.rstrip()}"
                )

            try:
                targets.append([float(part) for part in parts])
            except ValueError as exc:
                raise ValueError(f"{position_path} 第 {line_no} 行存在非数字关节角: {raw_line.rstrip()}") from exc

    if not targets:
        raise ValueError(f"{position_path} 中没有可用的目标关节角数据")

    logger.info("从 %s 读取到 %s 组目标关节角", position_path, len(targets))
    return targets


def joints_reached(current_joints, target_joints, tolerance=JOINT_REACHED_TOLERANCE):
    """判断当前反馈关节角是否已经到达目标关节角。"""
    return max(abs(current_joints[i] - target_joints[i]) for i in range(7)) < tolerance


def wait_until_target_reached(robot, dcss, target_joints, timeout_sec=MOVE_TIMEOUT_SEC):
    """等待机械臂运动到目标关节角；返回到位时的最新订阅数据。"""
    start_time = time.time()
    latest = None

    while time.time() - start_time < timeout_sec:
        latest = subscribe_latest(robot, dcss)
        if not latest:
            time.sleep(0.05)
            continue

        err_code = latest["states"][ARM_INDEX]["err_code"]
        if err_code != 0:
            raise RuntimeError(f"机械臂 A 运动过程中出现错误码: {err_code}")

        current_joints = latest["outputs"][ARM_INDEX]["fb_joint_pos"]
        if joints_reached(current_joints, target_joints):
            return latest

        time.sleep(0.05)

    if latest:
        current_joints = latest["outputs"][ARM_INDEX]["fb_joint_pos"]
        max_error = max(abs(current_joints[i] - target_joints[i]) for i in range(7))
        raise TimeoutError(
            f"等待机械臂到位超时，最大关节误差 {max_error:.4f} deg，当前关节角: {current_joints}"
        )
    raise TimeoutError("等待机械臂到位超时，且无法订阅当前机械臂状态")


def move_to_target(robot, dcss, target_joints, vel_ratio, acc_ratio):
    """使用位置模式关节空间规划接口运动到目标关节角。"""
    sub_data = subscribe_latest(robot, dcss)
    if not sub_data:
        raise RuntimeError("运动前无法订阅当前机械臂状态")

    start_joints = sub_data["outputs"][ARM_INDEX]["fb_joint_pos"]
    logger.info("start joints(deg): %s", [round(v, 4) for v in start_joints])
    logger.info("target joints(deg): %s", [round(v, 4) for v in target_joints])

    # setPln_joint 要求速度/加速度是 0~1 的浮点比例，这里由命令行百分比转换而来。
    pln_vel = max(0.01, min(1.0, float(vel_ratio) / 100.0))
    pln_acc = max(0.01, min(1.0, float(acc_ratio) / 100.0))
    if not robot.setPln_joint(ARM, start_joints, target_joints, pln_vel, pln_acc):
        raise RuntimeError("关节空间规划下发失败，请检查起点、目标点或机械臂限位")

    wait_until_target_reached(robot, dcss, target_joints)
    # 到位后短暂停顿，降低机械臂残余振动和相机曝光不同步对图像的影响。
    time.sleep(SETTLE_TIME_SEC)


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


def get_joint_file_path(data_dir):
    """生成与图像文件夹同名的关节角度文件路径。"""
    folder_name = os.path.basename(os.path.normpath(data_dir))
    return os.path.join(data_dir, f"{folder_name}{JOINT_FILE_EXT}")


def save_sample(data_dir, count, image, joints, pose, fk_mat):
    """保存一组标定数据：图像、关节角、人工查看位姿和原始 FK 4x4 矩阵一一对应。"""
    image_path = os.path.join(data_dir, f"{count}.jpg")
    poses_path = os.path.join(data_dir, "poses.txt")
    joints_path = get_joint_file_path(data_dir)
    matrix_dir = os.path.join(data_dir, ROBOT_MATRIX_DIRNAME)
    matrix_path = os.path.join(matrix_dir, f"{count}.csv")
    joints_file_pos = os.path.getsize(joints_path) if os.path.exists(joints_path) else 0
    poses_file_pos = os.path.getsize(poses_path) if os.path.exists(poses_path) else 0

    # 先保存图像；若后续关节角、位姿或矩阵写入失败，会删除相关文件，避免数据错位。
    if not cv2.imwrite(image_path, image):
        raise RuntimeError(f"图像保存失败: {image_path}")

    try:
        os.makedirs(matrix_dir, exist_ok=True)
        # 与本次图像文件夹同名的 txt 保存每张图片对应的一组 7 轴反馈关节角，单位为度。
        with open(joints_path, "a+", encoding="utf-8") as f:
            f.write(",".join(f"{value:.10f}" for value in joints) + "\n")

        with open(poses_path, "a+", encoding="utf-8") as f:
            f.write(",".join(f"{value:.10f}" for value in pose) + "\n")

        fk_matrix = np.asarray(fk_mat, dtype=np.float64)
        if fk_matrix.shape != (4, 4):
            raise RuntimeError(f"FK 矩阵尺寸错误: {fk_matrix.shape}")

        # 保存 SDK 正运动学直接输出的原始矩阵；平移单位保持 SDK 输出单位，计算脚本读取时统一换算。
        np.savetxt(matrix_path, fk_matrix, delimiter=",", fmt="%.10f")
    except Exception:
        for path, file_pos in ((joints_path, joints_file_pos), (poses_path, poses_file_pos)):
            try:
                with open(path, "r+", encoding="utf-8") as f:
                    f.truncate(file_pos)
            except OSError:
                pass

        for path in (image_path, matrix_path):
            try:
                os.remove(path)
            except OSError:
                pass
        raise

    return image_path, joints_path, poses_path, matrix_path


def start_realsense():
    """启动 RealSense D457 彩色流。"""
    pipeline = rs.pipeline()
    config = rs.config()
    # D457 通过 RealSense SDK 使用普通 color stream 采集彩色图像。
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)

    try:
        profile = pipeline.start(config)
        device_name = profile.get_device().get_info(rs.camera_info.name)
        logger.info("RealSense 相机启动成功: %s", device_name)
    except Exception as exc:
        popup_message("提醒", f"RealSense D457 相机连接异常: {exc}")
        raise

    return pipeline


def collect_loop(robot, dcss, kine, data_dir, scale, targets, vel_ratio, acc_ratio):
    """主采集循环：按 position.txt 的关节角顺序运动，到位后自动保存图像和末端位姿。"""
    pipeline = start_realsense()
    count = 1

    logger.info("开始位置模式自动采集，共 %s 组目标关节角。按 q 或 ESC 可中断。", len(targets))

    try:
        for target_joints in targets:
            logger.info("===开始执行第 %s/%s 组目标关节角===", count, len(targets))
            move_to_target(robot, dcss, target_joints, vel_ratio, acc_ratio)

            # 运动到位后取一帧最新彩色图像；保存时仍使用 RealSense 输出的原始彩色帧。
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                raise RuntimeError("RealSense 未获取到彩色图像帧")

            color_image = np.asanyarray(color_frame.get_data())
            display_image = cv2.resize(
                color_image,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA,
            )
            cv2.imshow(CAMERA_WINDOW, display_image)

            key = cv2.waitKey(300) & 0xFF
            if key in (ord("q"), 27):
                logger.info("用户中断自动采集")
                break

            try:
                # 到位后读取机器人反馈关节角，再计算 FK，确保图像和实际机械臂位姿对应。
                joints, xyzabc, pose, fk_mat = get_current_tcp_pose(robot, dcss, kine)
                image_path, joints_path, _, matrix_path = save_sample(data_dir, count, color_image, joints, pose, fk_mat)
                logger.info("===采集第 %s 组数据成功===", count)
                logger.info("image: %s", image_path)
                logger.info("joints: %s", joints_path)
                logger.info("fk matrix: %s", matrix_path)
                logger.info("joint(deg): %s", [round(v, 4) for v in joints])
                logger.info("tcp XYZABC(mm/deg): %s", [round(v, 6) for v in xyzabc])
                logger.info("saved pose(m/rad): %s", [round(v, 10) for v in pose])
                count += 1
            except Exception as exc:
                logger.error("本次数据采集失败: %s", exc)
                raise
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


def shutdown_robot(robot):
    """位置模式自动采集完成后，下使能并释放机器人内存。"""
    if not robot:
        return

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
        targets = load_position_targets(POSITION_FILE)
        kine = init_kinematics()
        robot, dcss = init_robot(args.robot_ip, args.vel, args.acc)
        collect_loop(robot, dcss, kine, data_dir, args.scale, targets, args.vel, args.acc)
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
