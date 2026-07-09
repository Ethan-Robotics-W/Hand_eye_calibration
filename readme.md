TJ_hand_eye_calibration中为手眼标定代码

    TJ_collect_data.py为手眼标定数据采集代码                                        80%
    TJ_compute_calibration.py为手眼标定计算代码                                    未开始
    TJ_save_pose_in_hand.py为将机械臂末端位姿由笛卡尔坐标转换为齐次变换矩阵的脚本代码     未开始
    注：，通过天机SDK直接获取机器人位姿矩阵即可不使用TJ_save_pose_in_hand.py

    需要将对应的.so文件放在代码同级目录下或者在引用时指定路径



    pose.txt和position.txt的计算结果与上位机显示结果不一致，请勿使用