import mujoco
import mujoco.mjx as mjx
import jax
import time
import numpy as np

# 1. 加载模型（用你熟悉的 Franka）
franka_xml = r'D:\Python 3.13\Lib\site-packages\genesis\assets\xml\franka_emika_panda\panda.xml'
model = mujoco.MjModel.from_xml_path(franka_xml)
data = mujoco.MjData(model)

# 2. 将模型和数据迁移到 MJX（GPU）
#    put_model 把 MjModel 转换成 MJX 可以用的 GPU 版本
mjx_model = mjx.put_model(model)
mjx_data = mjx.make_data(model)   # 创建 GPU 上的数据

# 3. 确保 JAX 使用 GPU（默认会检测，但你可以显式指定）
print("JAX 设备:", jax.devices())
print("MJX 数据所在设备:", mjx_data.qpos.devices())

# 4. 定义一帧的仿真步进函数（用 jax.jit 编译到 XLA）
@jax.jit
def step(mjx_data, ctrl):
    mjx_data = mjx_data.replace(ctrl=ctrl)   # 施加控制力矩
    mjx_data = mjx.step(mjx_model, mjx_data) # 物理步进
    return mjx_data

# 5. 设置一个简单的控制力矩（让第一个关节持续受力）
ctrl = jax.numpy.zeros(model.nu)
ctrl = ctrl.at[0].set(5.0)   # 关节0施加5 N·m

# 6. 预热：JIT 编译
for _ in range(10):
    mjx_data = step(mjx_data, ctrl)

# 7. 计时 GPU 仿真 500 步
start = time.perf_counter()
for _ in range(500):
    mjx_data = step(mjx_data, ctrl)
# 注意：JAX 是异步执行的，需要等待计算结果才能准确计时
jax.block_until_ready(mjx_data)
elapsed = time.perf_counter() - start
avg_ms = (elapsed / 500) * 1000
print(f"【MJX GPU】平均步时: {avg_ms:.4f} ms, 等效 FPS: {1000/avg_ms:.0f}")

# 8. 对比：纯 CPU 速度（使用原始 MuJoCo）
cpu_data = mujoco.MjData(model)
cpu_ctrl = np.zeros(model.nu)
cpu_ctrl[0] = 5.0

# 预热
for _ in range(100):
    cpu_data.ctrl[:] = cpu_ctrl
    mujoco.mj_step(model, cpu_data)

start = time.perf_counter()
for _ in range(500):
    cpu_data.ctrl[:] = cpu_ctrl
    mujoco.mj_step(model, cpu_data)
elapsed = time.perf_counter() - start
avg_ms_cpu = (elapsed / 500) * 1000
print(f"【CPU 原生】平均步时: {avg_ms_cpu:.4f} ms, 等效 FPS: {1000/avg_ms_cpu:.0f}")
