# Hand_eye_calibration

天机机械臂（Tianji M3，3 kg 负载）与 Intel RealSense D435i 的手眼标定（eye-in-hand）项目。

> **项目属性**：公司项目（独立完成）  
> **部署平台**：NVIDIA Jetson AGX Orin 64GB 开发板，已完成标定流程部署与验证  
> **独立完成内容**：关节角与图像同步采集、机械臂运动学正解、棋盘格位姿求解、Tsai 手眼标定、相机内参与畸变校正、重投影误差评估  
> **说明**：本仓库为作者在职期间独立完成的公司项目技术整理，仅用于技术展示与存档。

## 标定方案

- **标定类型**：eye-in-hand（相机固定在机械臂末端，标定相机相对末端的变换）
- **机械臂**：天机 M3 七轴机械臂（3 kg 负载），通过天机 SDK 读取关节角并控制运动到位
- **相机**：Intel RealSense D435i（仓库提供相机内参读取脚本与配置文件）
- **标定算法**：OpenCV `calibrateHandEye`，`cv2.CALIB_HAND_EYE_TSAI`
- **数据样本**：24 组棋盘格图像与对应关节角（数据位于 `eye_hand_data/`）
- **输出**：`calibration/hand_eye_result.yaml`（旋转矩阵、平移向量、四元数、4×4 齐次变换矩阵、相机内参与畸变系数）以及 `calibration/HandEyeMatrix.csv`、`calibration/RobotToolPose.csv`

`calibration/hand_eye_result.yaml` 主要字段示例：

```yaml
description: camera pose relative to robot tool for eye-in-hand calibration
method: cv2.CALIB_HAND_EYE_TSAI
pose_source: joint_file_fk
sample_count: 24
robot_translation_scale: 0.001
rotation_matrix: [...]
translation_vector: [-0.1265, 0.0416, -0.0010]
quaternion_xyzw: [...]
hand_eye_matrix: [...]
camera_matrix: [...]
dist_coeffs: [...]
```

> 实际数值以仓库中的 [`calibration/hand_eye_result.yaml`](calibration/hand_eye_result.yaml) 为准。

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `TJ_collect_data.py` | 手眼标定数据采集：连接天机机械臂、控制移动到目标关节角、等待到位、记录关节角并保存棋盘格图像 |
| `TJ_collect_data_manual.py` | 手动触发采样的数据采集脚本 |
| `TJ_compute_in_hand.py` | 标定计算主程序：棋盘格角点检测、PnP 位姿估计、机械臂正解、Tsai 手眼标定与结果保存 |
| `TJ_save_pose_in_hand.py` | 将机械臂末端位姿由笛卡尔坐标转换为齐次变换矩阵（可直接使用天机 SDK 位姿矩阵时无需运行） |
| `get_camera_parameter.py` | 读取 RealSense 相机内参 |
| `eye_hand_data/` | 采集数据（关节角文件与棋盘格图像） |
| `calibration/` | 标定结果：`hand_eye_result.yaml`、`HandEyeMatrix.csv`、`RobotToolPose.csv` |
| `tools/` | 相机内参/畸变校正（`distortion_correction.py`）、重投影误差评估（`eval_KD.py`）等辅助脚本 |
| `parameter.txt`、`D457_camera_parameter.txt` | 相机参数与配置文件 |

## 标定流程

1. 固定棋盘格标定板，确保机械臂在多个姿态下相机都能完整拍摄棋盘格。
2. 运行 `TJ_collect_data.py`（或手动采集脚本），控制机械臂依次到达预设关节角，记录关节角并保存图像；运动到位判断默认使用 0.05 的关节角误差阈值（可根据上位机数据调整）。
3. 运行 `TJ_compute_in_hand.py`：
   - 对棋盘格图像做角点检测，使用 `solvePnP` 估计标定板相对相机的位姿；
   - 根据关节角与机械臂运动学正解计算末端位姿；
   - 调用 `cv2.calibrateHandEye`（Tsai 方法）求解相机相对末端的旋转矩阵 `R` 与平移向量 `t`；
   - 将结果写入 `calibration/hand_eye_result.yaml`、`calibration/HandEyeMatrix.csv` 和 `calibration/RobotToolPose.csv`。
4. 使用 `tools/eval_KD.py` 评估相机内参与畸变系数的重投影误差；必要时使用 `tools/distortion_correction.py` 进行去畸变处理。

## 运行环境

- Ubuntu 22.04 + Python 3.10+
- 依赖：`numpy`、`opencv-python`、`pyrealsense2`、`PyYAML`、`scipy`，以及天机机械臂 SDK（`SDK_PYTHON`）
- 天机 SDK：需将对应的 `.so` 动态库放在代码同级目录或通过配置指定路径
- 端侧部署：已在 **NVIDIA Jetson AGX Orin 64GB** 开发板上完成标定流程部署与验证

## 注意事项

- `pose.txt` 与 `position.txt` 中的计算结果与机械臂上位机显示结果不一致，请勿直接使用；位姿数据以关节角经运动学正解计算的结果为准（`pose_source: joint_file_fk`）。
- 不同机械臂/相机的安装方式与棋盘格尺寸需要重新标定，不要直接复用本仓库的相机-末端外参。
- 标定精度依赖采集姿态的多样性与棋盘格角点检测质量，建议覆盖不同位置与朝向并检查重投影误差。
