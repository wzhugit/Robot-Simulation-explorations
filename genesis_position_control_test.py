import genesis as gs
import numpy as np
import tempfile, os

# 修正后的 MJCF：freejoint 仅用于身体，手臂关节在子 body 中
mjcf_str = """<mujoco model="human_robot_arm">
  <compiler angle="radian"/>
  <worldbody>
    <body name="body" pos="0 0 0.75">
      <freejoint/>
      <geom type="box" size="0.25 0.6 0.75" rgba="0.5 0.5 0.5 1"/>
      <inertial pos="0 0 0" mass="50" diaginertia="15 10 15"/>
      <!-- 左臂 body，位置相对于父body -->
      <body name="left_arm" pos="0 0.4 -0.5">
        <joint name="left" type="hinge" axis="0 -1 0" range="0 2.5"/>
        <geom type="box" size="0.05 0.05 0.25" rgba="1 0 0 1"/>
        <inertial pos="0 0 0" mass="7.5" diaginertia="0.004333 0.004333 0.008333"/>
      </body>
      <!-- 右臂 body -->
      <body name="right_arm" pos="0 -0.4 -0.5">
        <joint name="right" type="hinge" axis="0 -1 0" range="0 2.5"/>
        <geom type="box" size="0.05 0.05 0.25" rgba="0 0 1 1"/>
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

# 关节信息
print(f"Total DOFs: {robot.n_dofs}")
left_joint = robot.get_joint('left')
right_joint = robot.get_joint('right')
arm_dofs = left_joint.dofs_idx_local + right_joint.dofs_idx_local
print(f"Arm DOF indices: {arm_dofs}")
body_dofs = list(range(6))  # freejoint 对应的 6 个自由度

# 控制器参数
robot.set_dofs_kp(np.array([500, 500]), dofs_idx_local=arm_dofs)
robot.set_dofs_kv(np.array([50, 50]), dofs_idx_local=arm_dofs)
robot.set_dofs_stiffness(np.array([100, 100]), dofs_idx_local=arm_dofs)

# 固定身体，初始化手臂为0
print("Fixing body and initializing arms...")
for _ in range(100):
    robot.set_dofs_velocity(np.zeros(6), body_dofs)   # 身体不动
    robot.control_dofs_position(np.array([0.0, 0.0]), arm_dofs)
    scene.step()

# 测试控制：抬起到 2.0 rad
print("Moving arms to 2.0 rad...")
for i in range(500):
    robot.set_dofs_velocity(np.zeros(6), body_dofs)   # 每帧固定身体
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

os.unlink(temp_path)
