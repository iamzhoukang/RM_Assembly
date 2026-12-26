# 随动相机 TF

输入为带测量时间戳的 `/joint_states`（`sensor_msgs/msg/JointState`）。`robot_state_publisher` 用机械臂模型发布活动关节的 `/tf` 与固定关节的 `/tf_static`。相机链如下。

```text
arm_base → base_link → Link_1 → Link_2 → Link_3_1 → camera_optical
```

相机链需要 `Joint_1`、`Joint_2` 的实测角度（弧度），`Joint_3_1` 由模型按 `-Joint_2` 推导。整臂显示还需要其余独立关节的反馈。关节零位、正方向应与模型一致，关节和图像使用同一时钟。

## Ubuntu 22.04 / ROS 2 Humble

在 `Assembly_ws` 下构建、启动。

```bash
source /opt/ros/humble/setup.bash
rosdep install --from-paths src/enginer_description --ignore-src -r -y
colcon build --packages-select enginer_description --symlink-install
source install/setup.bash
ros2 launch enginer_description description.launch.py
```

`config/camera_mount.yaml` 中基座暂按重合处理，相机位姿为联调初值。确认 `arm_base → base_link`，并填入 `Link_3_1 → camera_optical` 的实测外参后，可将 `calibrated` 改为 `true`。XYZ 用米，RPY 用弧度；子帧的光学轴为 X 向右、Y 向下、Z 向前。另存一份配置后可用 `mount_config:=/绝对路径/camera_mount.yaml` 启动。

## 相机初装位置

按标定文件中的 MV-CS016-10UC 型号，机身长宽高按 29 × 29 × 30 mm 建模，30 mm 沿光轴。URDF 的方盒表示机身。6 mm 是镜头焦距；镜头外形、转接件和线缆的包络需按实物补充。[海康机器人规格书](https://www.szccoe.com/upload/download/2023-05/645611c575fd4.pdf)

选取 `Link_3_1` 三角平台靠大臂的一端。所有关节为零时，以 `base_link` 表示，机身中心暂放在 (132, 435, 272) mm，机身中心高出平台上表面约 24 mm。镜头朝向夹爪末端上方约 50 mm，向下约 10.4°。暂估光心在机身中心前 20 mm，换算后的 `Link_3_1 → camera_optical` 写在 YAML 中。已用零位 STL 检查中心视线；实际外参、支架孔位及全行程间隙仍待装机确认。

## 检查

在已加载工作空间的新终端运行以下命令，单独检查 TF 时可用示例角度代替电控反馈。接入电控前用 Ctrl+C 停止示例发布器。

```bash
ros2 topic pub -r 20 /joint_states sensor_msgs/msg/JointState \
  "{header: auto, name: ['Joint_1', 'Joint_2'], position: [0.0, 0.0]}"
```

在另一终端运行 `ros2 run tf2_ros tf2_echo base_link Link_3_1`。记下平台位姿，将第二个角从 0 改为 0.5 后重发。平台原点应移动约 0.178 m，朝向基本不变。再用 `ros2 run tf2_ros tf2_echo arm_base camera_optical` 查看整链。接实机时，同一条 TF 边只保留一个发布源。

启动相机与感知后，用 `ros2 topic echo /exchange_pose` 查看基座系结果。若 `/perception/status` 显示 `tf_unavailable`，检查反馈名称、时间戳及其是否覆盖图像时刻；若为 `perception_failed`，检查检测和 PnP。固定兑换站并移动机械臂，实测外参正确、时间对齐时，基座系下的兑换站位姿应保持稳定。
