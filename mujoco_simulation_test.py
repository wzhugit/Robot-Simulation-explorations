import mujoco
import mujoco.viewer
import numpy as np

# 1. 加载模型
franka_xml = r'D:\Python 3.13\Lib\site-packages\genesis\assets\xml\franka_emika_panda\panda.xml'
model = mujoco.MjModel.from_xml_path(franka_xml)
data = mujoco.MjData(model)

# 2. 控制参数
kp = 100.0   # 比例增益
kd = 10.0    # 微分增益

# 3. 获取初始关节位置（作为其他关节的参考）
initial_qpos = data.qpos[:model.nu].copy()

# 4. 仿真循环（带查看器）
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        # 4.1 根据当前仿真时间，计算期望轨迹
        t = data.time   # 当前仿真时间（从 0 开始累积）
        desired_qpos = initial_qpos.copy()
        
        # 让关节 0 跟踪正弦轨迹：幅值 0.5 rad，频率 0.5 Hz
        desired_qpos[0] = 0.5 * np.sin(2.0 * np.pi * 0.5 * t)

        desired_qpos[1] = 0.5 * np.cos(2.0 * np.pi * 0.5 * t)

        # 你也可以让其他关节一起动，例如关节 1 跟踪余弦
        # desired_qpos[1] = 0.3 * np.cos(2.0 * np.pi * 0.3 * t)

        # 4.2 重力补偿（只取驱动器对应的分量）
        mujoco.mj_rne(model, data, 0, np.zeros(model.nv))
        gravity_torque = data.qfrc_bias[:model.nu]

        # 4.3 PD 控制力矩
        current_qpos = data.qpos[:model.nu]
        current_qvel = data.qvel[:model.nu]
        pd_torque = kp * (desired_qpos - current_qpos) - kd * current_qvel

        # 4.4 总力矩
        data.ctrl[:] = pd_torque + gravity_torque

        # 4.5 推进仿真
        mujoco.mj_step(model, data)

        # 4.6 同步查看器
        viewer.sync()
