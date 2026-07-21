import mujoco
import mujoco.viewer
import numpy as np
import time

xml_string = """
<mujoco model="arm2d">
  <compiler angle="degree"/>
  <option timestep="0.01"/>

  <worldbody>
    <body name="base" pos="0 0 0">
      <joint name="shoulder" type="hinge" axis="0 0 1"/>
      <geom name="link1" type="capsule" fromto="0 0 0 0.5 0 0" size="0.05" rgba="0.8 0.2 0.2 1"/>
      <body name="arm2" pos="0.5 0 0">
        <joint name="elbow" type="hinge" axis="0 0 1"/>
        <geom name="link2" type="capsule" fromto="0 0 0 0.4 0 0" size="0.05" rgba="0.2 0.2 0.8 1"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <position name="motor1" joint="shoulder" kp="80" kv="20" ctrllimited="true" ctrlrange="-3.14 3.14"/>
    <position name="motor2" joint="elbow"   kp="80" kv="20" ctrllimited="true" ctrlrange="-3.14 3.14"/>
  </actuator>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(xml_string)
data = mujoco.MjData(model)

q_des = np.array([0.5, -0.8])
Kp = np.array([50.0, 50.0])
Kd = np.array([20.0, 20.0])

timestep = model.opt.timestep

# 时间缩放因子：1.0 = 实时；<1.0 = 慢动作（推荐 0.1~0.3）
time_scale = 0.2

print("启动可视化，按 ESC 退出...")

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.distance = 3.0
    viewer.cam.azimuth = 90
    viewer.cam.elevation = -20
    viewer.sync()

    while viewer.is_running():
        step_start = time.time()

        # PD 控制
        q = data.qpos.copy()
        qv = data.qvel.copy()
        data.ctrl[:] = q_des

        mujoco.mj_step(model, data)
        viewer.sync()

        # 根据缩放因子调整睡眠时间
        # 原始实时：sleep(timestep - elapsed)
        # 现在：sleep(timestep/time_scale - elapsed) 让画面变慢
        elapsed = time.time() - step_start
        sleep_duration = timestep / time_scale - elapsed
        if sleep_duration > 0:
            time.sleep(sleep_duration)

print("仿真结束。")
