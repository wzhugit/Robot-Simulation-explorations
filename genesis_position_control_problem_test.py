import genesis as gs
import numpy as np
import tempfile, os

# 恢复原始 URDF 的尺寸与位置
# body: 0.5 x 1.2 x 1.5 (XYZ半长)
# 左臂: 0.1 x 0.1 x 0.5，偏移 0 0.4 -0.5
# 关节位置: 0 0 0.3（相对于body中心）
mjcf_str = """<mujoco model="human_robot_arm">
  <compiler angle="radian"/>
  <worldbody>
    <body name="body" pos="0 0 0.75">
      <freejoint/>
      <geom type="box" size="0.25 0.6 0.75" rgba="0.5 0.5 0.5 1"/>
      <inertial pos="0 0 0" mass="50" diaginertia="15 10 15"/>
      <!-- 左臂 body，位置与原始URDF一致：关节在 body 中心上方 0.3，手臂质心在 0 0.4 -0.5 -->
      <body name="left_arm" pos="0 0.4 -0.5">
        <joint name="left" type="hinge" pos="0 0 0.3" axis="0 -1 0" range="0 2.5"/>
        <geom type="box" size="0.05 0.05 0.25" pos="0 0 0" rgba="1 0 0 1"/>
        <inertial pos="0 0 0" mass="7.5" diaginertia="0.004333 0.004333 0.008333"/>
      </body>
      <!-- 右臂 -->
      <body name="right_arm" pos="0 -0.4 -0.5">
        <joint name="right" type="hinge" pos="0 0 0.3" axis="0 -1 0" range="0 2.5"/>
        <geom type="box" size="0.05 0.05 0.25" pos="0 0 0" rgba="0 0 1 1"/>
        <inertial pos="0 0 0" mass="7.5" diaginertia="0.004333 0.004333 0.008333"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""

# 写入临时文件
with tempfile.NamedTemporaryFile(mode='w', suffix='.xml', delete=False, encoding='utf-8') as f:
    f.write(mjcf_str)
    temp_path = f.name

gs.init(backend=gs.cuda)

scene = gs.Scene(
    show_viewer=True,
    viewer_options=gs.options.ViewerOptions(res=(720, 640), max_FPS=60),
    rigid_options=gs.options.RigidOptions(dt=0.01, gravity=(0, 0, -3)),
)

robot = scene.add_entity(gs.morphs.MJCF(file=temp_path, pos=(0,0,0)))
scene.build()

# 获取手臂 DOF（freejoint 占 0~5，手臂从 6 开始）
left_dof = robot.get_joint('left').dofs_idx_local   # 应为 [6]
right_dof = robot.get_joint('right').dofs_idx_local # 应为 [7]
arm_dofs = left_dof + right_dof
body_dofs = list(range(6))

print(f"Arm DOF indices: {arm_dofs}")

# 控制参数（可根据需要自行调整）
robot.set_dofs_kp(np.array([500, 500]), dofs_idx_local=arm_dofs)
robot.set_dofs_kv(np.array([50, 50]), dofs_idx_local=arm_dofs)
robot.set_dofs_stiffness(np.array([100, 100]), dofs_idx_local=arm_dofs)

# 初始化：固定身体，手臂位置设为 0
print("Fixing body and initializing...")
for _ in range(100):
    robot.set_dofs_velocity(np.zeros(6), body_dofs)
    robot.control_dofs_position(np.array([0.0, 0.0]), arm_dofs)
    scene.step()

# 测试：抬起到 2.0 rad
print("Moving arms to target...")
for i in range(200):
    robot.set_dofs_velocity(np.zeros(6), body_dofs)
    robot.control_dofs_position(np.array([2.0, 2.0]), arm_dofs)
    scene.step()
    if i % 100 == 0:
        print(f"Step {i}: {robot.get_dofs_position(arm_dofs)}")

# 保持
print("Holding...")
for _ in range(200):
    robot.set_dofs_velocity(np.zeros(6), body_dofs)
    robot.control_dofs_position(np.array([2.0, 2.0]), arm_dofs)
    scene.step()

# 交替运行
print("Moving arms to alternatively...")
for i in range(500):
    robot.set_dofs_velocity(np.zeros(6), body_dofs)
    if i % 5 < 2:
        robot.control_dofs_position(np.array([2.0, -2.0]), arm_dofs)
        scene.step()
    else:
        robot.control_dofs_position(np.array([-2.0, 2.0]), arm_dofs)
        scene.step()
        
os.unlink(temp_path)
