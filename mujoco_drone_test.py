import mujoco
import mujoco.viewer
import numpy as np
import time

# 模型：site 作为螺旋桨桨叶（视觉旋转，零质量，无物理干扰）
xml = """
<mujoco model="quadrotor">
    <compiler angle="degree" coordinate="local" inertiafromgeom="true"/>
    <option timestep="0.005" gravity="0 0 -9.81"/>
    <worldbody>
        <geom type="plane" size="10 10 0.1" rgba="0.7 0.7 0.7 1"/>

        <body name = "cube" pos = "1 0 0.25">
            <geom type = "box" size = "0.5 0.5 0.5" mass = "1" rgba = "0 0.8 0 1"/>
        </body>
    
        <body name="drone" pos="0 0 0.05">
            <joint type="free"/>
            <geom type="box" size="0.1 0.1 0.02" mass="0.5" rgba="0.2 0.2 0.8 1"/>
            <body name="rotor1" pos="0.2 0 0.02">
                <site name="blade1" type="box" size="0.08 0.01 0.003" rgba="1 0 0 1"/>
            </body>
            <body name="rotor2" pos="-0.2 0 0.02">
                <site name="blade2" type="box" size="0.08 0.01 0.003" rgba="0 1 0 1"/>
            </body>
            <body name="rotor3" pos="0 0.2 0.02">
                <site name="blade3" type="box" size="0.08 0.01 0.003" rgba="0 0 1 1"/>
            </body>
            <body name="rotor4" pos="0 -0.2 0.02">
                <site name="blade4" type="box" size="0.08 0.01 0.003" rgba="1 1 0 1"/>
            </body>
        </body>
    </worldbody>
    <equality>
        <weld active = "true" body1 = "cube"/>
   </equality>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)

drone_id = model.body("drone").id
blade_site_ids = [model.site(f"blade{i+1}").id for i in range(4)]
free_dof_adr = model.jnt_dofadr[0]  # 自由关节 dof 起始 (0)

mass = 0.5
weight = mass * 9.81

# 控制器参数
Kp_pos = np.array([0.4, 0.4, 4.0])   # 位置环比例增益
Kd_pos = np.array([0.2, 0.2, 3.0])   # 速度环阻尼
Kp_att = np.array([2.5, 2.5, 2.0])   # 姿态环比例（滚转、俯仰、偏航）
Kd_att = np.array([1.2, 1.2, 1.5])   # 姿态环阻尼
max_tilt = 0.25                        # 最大推力倾斜角的正切值 (约 14°)
max_torque = 0.7                       # 力矩限幅 (N·m)

prop_speed = 500.0  # 螺旋桨视觉转速 (rad/s)

def rot_z(angle):
    c = np.cos(angle); s = np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def quat2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z),   2*(x*z+w*y)],
        [2*(x*y+w*z),   1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y),   2*(y*z+w*x),   1-2*(x*x+y*y)]
    ])

def get_yaw(quat):
    return np.arctan2(2*(quat[0]*quat[3] + quat[1]*quat[2]),
                      1 - 2*(quat[2]**2 + quat[3]**2))

# 机动序列 (t_start, t_end, 目标位置 [x,y,z], 目标偏航角 rad)
sequence = [
    (0,   12,  np.array([0.0, 0.0, 1.5]), 0.0),                # 起飞
    (12,  18,  np.array([0.0, 0.0, 1.5]), 0.0),                # 悬停
    (18,  26,  np.array([0.0, 0.0, 2.5]), 0.0),                # 上升
    (26,  34,  np.array([0.0, 0.0, 1.0]), 0.0),                # 下降
    (34,  50,  np.array([0.0, 0.0, 1.0]), np.deg2rad(180)),    # 偏航 180°
    (50,  70,  np.array([2.0, 0.0, 1.0]), np.deg2rad(180)),    # 前进 2m (俯仰)
    (70,  90,  np.array([0.0, 0.0, 1.0]), np.deg2rad(180)),    # 后退 (俯仰)
    (90,  110, np.array([0.0, 2.0, 1.0]), np.deg2rad(180)),    # 左移 2m (滚转)
    (110, 130, np.array([0.0, 0.0, 1.0]), np.deg2rad(180)),    # 右移 (滚转)
    (130, 999, np.array([0.0, 0.0, 1.0]), 0.0)                 # 回正悬停
]

print("全机动序列开始，螺旋桨旋转...", flush=True)

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.distance = 5.0
    viewer.cam.azimuth = 45
    viewer.cam.elevation = -30
    viewer.cam.lookat = [0, 0, 1.2]

    step = 0
    angle = 0.0
    dt = model.opt.timestep

    while viewer.is_running():
        t = step * dt   # 单调递增仿真时间

        # 确定当前任务段
        target_pos = None
        target_yaw = 0.0
        for t0, t1, pos, yaw in sequence:
            if t0 <= t < t1:
                target_pos = pos
                target_yaw = yaw
                break
        if target_pos is None:
            target_pos = sequence[-1][2]
            target_yaw = sequence[-1][3]

        # 读取状态
        pos = data.qpos[:3].copy()
        vel = data.qvel[:3].copy()
        quat = data.qpos[3:7].copy()
        omega_world = data.qvel[3:6].copy()
        R_wb = quat2rotmat(quat)          # world -> body 旋转矩阵
        omega_body = R_wb @ omega_world    # 机体角速度
        yaw_curr = get_yaw(quat)          # 当前偏航角

        # 位置误差
        e_pos = target_pos - pos

        # ---- 位置控制器 → 期望加速度（世界系）----
        des_acc_world = Kp_pos * e_pos - Kd_pos * vel

        # 限制水平加速度，确保最大倾斜角
        des_acc_world[0] = np.clip(des_acc_world[0], -9.81 * max_tilt, 9.81 * max_tilt)
        des_acc_world[1] = np.clip(des_acc_world[1], -9.81 * max_tilt, 9.81 * max_tilt)

        # 如果水平位置误差极小，强制期望加速度为零，保持水平悬停
        if np.linalg.norm(e_pos[:2]) < 0.02:
            des_acc_world[:2] = 0.0

        # 期望推力方向（世界系，向上为正）
        thrust_dir = np.array([des_acc_world[0], des_acc_world[1], des_acc_world[2] + 9.81])
        thrust_dir = thrust_dir / np.linalg.norm(thrust_dir)

        # 总推力大小（需补偿重力并产生期望加速度）
        F_total = mass * np.linalg.norm(des_acc_world + np.array([0, 0, 9.81]))

        # ---- 姿态控制器 ----
        # 期望机体 z 轴 (推力方向)
        des_z = thrust_dir

        # 期望机体 x 轴：基于目标偏航角，并与 des_z 正交化
        des_x_horiz = np.array([np.cos(target_yaw), np.sin(target_yaw), 0.0])
        des_x = des_x_horiz - np.dot(des_x_horiz, des_z) * des_z
        des_x = des_x / np.linalg.norm(des_x)
        des_y = np.cross(des_z, des_x)

        # 期望旋转矩阵 (body -> world)
        R_des_body2world = np.column_stack((des_x, des_y, des_z))
        # 期望旋转矩阵 (world -> body)
        R_des_world2body = R_des_body2world.T

        # 姿态误差：R_err = R_des_world2body * R_wb.T
        R_err = R_des_world2body @ R_wb.T

        # 提取轴角
        angle_err = np.arccos(np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0))
        if angle_err > 1e-6:
            axis_err = np.array([R_err[2,1] - R_err[1,2],
                                 R_err[0,2] - R_err[2,0],
                                 R_err[1,0] - R_err[0,1]])
            axis_err = axis_err / (2 * np.sin(angle_err))
        else:
            axis_err = np.zeros(3)

        # 机体坐标系下的力矩 (PD 控制)
        torque_body = Kp_att * angle_err * axis_err - Kd_att * omega_body
        torque_body = np.clip(torque_body, -max_torque, max_torque)

        # 转换到世界系
        torque_world = R_wb.T @ torque_body

        # 施加广义力（世界系力+力矩）
        data.qfrc_applied[free_dof_adr:free_dof_adr+3] = F_total * des_z
        data.qfrc_applied[free_dof_adr+3:free_dof_adr+6] = torque_world

        # 物理步进
        mujoco.mj_step(model, data)

        # 螺旋桨视觉旋转 (更新 site 的旋转矩阵)
        angle += prop_speed * dt
        drone_rot = data.xmat[drone_id].reshape(3, 3)   # 机体世界旋转矩阵
        local_rot = rot_z(angle)
        world_rot = drone_rot @ local_rot
        for sid in blade_site_ids:
            data.site_xmat[sid] = world_rot.T.ravel()

        viewer.sync()

        if step % 200 == 0:
            print(f"t={t:.1f}s, pos=[{pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f}], yaw={np.rad2deg(yaw_curr):.0f}°", flush=True)
        step += 1
        time.sleep(0.001)
