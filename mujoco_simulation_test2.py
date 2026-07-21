import mujoco
import mujoco.viewer
import time

spec = mujoco.MjSpec()

# 可选：让世界看得更清楚
spec.option.gravity = [0, 0, -9.8]
spec.option.timestep = 0.01

# 灰色地面
spec.worldbody.add_geom(
    type=mujoco.mjtGeom.mjGEOM_PLANE,
    size=[10, 10, 1],
    rgba=[0.8, 0.8, 0.8, 1]
)

# 一个带自由关节的红色球体
body = spec.worldbody.add_body(
    name="ball",
    pos=[0, 0, 3],          # 离地 3 米
)
# 自由关节让球受重力下落
body.add_joint(type=mujoco.mjtJoint.mjJNT_FREE)

body.add_geom(
    name='my_geom',
    type=mujoco.mjtGeom.mjGEOM_SPHERE,
    size=[0.2],             # 半径 0.2
    mass=1.0,               # 质量 1 kg
    rgba=[1, 0, 0, 1],
)

model = spec.compile()
data = mujoco.MjData(model)

step = 0
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        time.sleep(0.05)
        mujoco.mj_step(model, data)
        viewer.sync()
        #time.sleep(0.05)
##        if step % 10 ==0:
##            print(f"step {step}, z= {data.qpos[2]:.4f}")
        step += 1
        
        



'''
import mujoco
import mujoco.viewer

spec = mujoco.MjSpec()

# 可选：让世界看得更清楚
#spec.option.gravity = [0, 0, -9.81]
#spec.option.timestep = 0.01

spec.modelname = "my model"
body = spec.worldbody.add_body(
    pos=[1, 2, 3],
    quat=[0, 1, 0, 0],
)
geom = body.add_geom(
    name='my_geom',
    type=mujoco.mjtGeom.mjGEOM_SPHERE,
    size=[0.2],             # 半径 0.2
    mass=1.0,               # 质量 1 kg
    rgba=[1, 0, 0, 1],
)

model = spec.compile()
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
'''
