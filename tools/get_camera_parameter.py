#!/usr/bin/env python3
# coding=utf-8
"""
读取已连接 Intel RealSense 相机的内参、分辨率和畸变参数，并保存到 txt 文件。

默认读取 TJ_collect_data.py 使用的彩色流参数：1280x720, bgr8, 60fps。
"""
import argparse
import os
from datetime import datetime

import pyrealsense2 as rs


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT = os.path.join(CURRENT_DIR, "parameter.txt")


def distortion_to_text(model):
    """将 RealSense 畸变模型转换为便于阅读的字符串。"""
    model_text = str(model).split(".")[-1]
    ros_name_map = {
        "brown_conrady": "plumb_bob",
        "inverse_brown_conrady": "inverse_brown_conrady",
        "ftheta": "equidistant",
        "kannala_brandt4": "equidistant",
        "none": "none",
    }
    return model_text, ros_name_map.get(model_text, model_text)


def stream_from_name(name):
    """将命令行流名称转换为 pyrealsense2 stream 枚举。"""
    streams = {
        "color": rs.stream.color,
        "depth": rs.stream.depth,
        "infrared": rs.stream.infrared,
    }
    if name not in streams:
        raise ValueError(f"unsupported stream: {name}")
    return streams[name]


def format_matrix(values, cols):
    """将一维列表格式化为多行矩阵文本。"""
    rows = []
    for row_start in range(0, len(values), cols):
        row = values[row_start : row_start + cols]
        rows.append("    " + ", ".join(f"{value:.12g}" for value in row))
    return "\n".join(rows)


def build_parameter_text(device, stream_name, stream_profile, intrinsics):
    """生成 parameter.txt 内容。"""
    model_text, ros_distortion_model = distortion_to_text(intrinsics.model)

    k_matrix = [
        intrinsics.fx,
        0.0,
        intrinsics.ppx,
        0.0,
        intrinsics.fy,
        intrinsics.ppy,
        0.0,
        0.0,
        1.0,
    ]
    r_matrix = [
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ]
    p_matrix = [
        intrinsics.fx,
        0.0,
        intrinsics.ppx,
        0.0,
        0.0,
        intrinsics.fy,
        intrinsics.ppy,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
    ]

    fps = stream_profile.fps()
    fmt = stream_profile.format()
    coeffs = list(intrinsics.coeffs)

    lines = [
        "# Intel RealSense camera parameters",
        f"# generated_at: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "device:",
        f"  name: {device.get_info(rs.camera_info.name)}",
        f"  serial_number: {device.get_info(rs.camera_info.serial_number)}",
        f"  firmware_version: {device.get_info(rs.camera_info.firmware_version)}",
        "",
        "stream:",
        f"  type: {stream_name}",
        f"  format: {fmt}",
        f"  fps: {fps}",
        "",
        f"height: {intrinsics.height}",
        f"width: {intrinsics.width}",
        f"distortion_model: {ros_distortion_model}",
        f"realsense_distortion_model: {model_text}",
        "",
        "D:",
        "  [" + ", ".join(f"{value:.12g}" for value in coeffs) + "]",
        "",
        "K:",
        format_matrix(k_matrix, 3),
        "",
        "R:",
        format_matrix(r_matrix, 3),
        "",
        "P:",
        format_matrix(p_matrix, 4),
        "",
        "intrinsics:",
        f"  fx: {intrinsics.fx:.12g}",
        f"  fy: {intrinsics.fy:.12g}",
        f"  cx: {intrinsics.ppx:.12g}",
        f"  cy: {intrinsics.ppy:.12g}",
        f"  coeffs: {coeffs}",
        "",
    ]
    return "\n".join(lines)


def get_camera_parameters(args):
    """启动 RealSense 数据流并读取当前生效 profile 的内参。"""
    pipeline = rs.pipeline()
    config = rs.config()
    stream = stream_from_name(args.stream)

    if args.stream == "infrared":
        config.enable_stream(stream, args.stream_index, args.width, args.height, rs.format.y8, args.fps)
    elif args.stream == "depth":
        config.enable_stream(stream, args.width, args.height, rs.format.z16, args.fps)
    else:
        config.enable_stream(stream, args.width, args.height, rs.format.bgr8, args.fps)

    try:
        profile = pipeline.start(config)
        device = profile.get_device()

        if args.stream == "infrared":
            video_profile = profile.get_stream(stream, args.stream_index).as_video_stream_profile()
        else:
            video_profile = profile.get_stream(stream).as_video_stream_profile()

        intrinsics = video_profile.get_intrinsics()
        text = build_parameter_text(device, args.stream, video_profile, intrinsics)

        output_path = os.path.abspath(args.output)
        with open(output_path, "w", encoding="utf-8") as file:
            file.write(text)

        return output_path, text
    finally:
        pipeline.stop()


def parse_args():
    parser = argparse.ArgumentParser(description="Read Intel RealSense camera intrinsics")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="输出参数文件路径，默认 parameter.txt")
    parser.add_argument("--stream", choices=["color", "depth", "infrared"], default="color")
    parser.add_argument("--stream-index", type=int, default=1, help="infrared 流编号，通常为 1 或 2")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    return parser.parse_args()


def main():
    args = parse_args()
    output_path, text = get_camera_parameters(args)
    print(text)
    print(f"saved: {output_path}")


if __name__ == "__main__":
    main()