#测试含有相机时核显能否达到6fps
import os
os.environ["MUJOCO_GL"] = "glfw"   # 核显使用 EGL 后端

import mujoco
import mujoco.viewer
import cv2
import numpy as np
import time

# ... 你的 XML 模型（盒子自由落体）
xml = """
<mujoco>
    <option gravity = "0 0 -10"/>
    <worldbody>
        <geom name="floor" type="plane" size="20 20 0.1"/>

        <light directional = "true" pos = "0 0 100" diffuse = "0.2 0.8 0.2"/>

        <body pos = "0 0 1">
            <freejoint/>
            <geom name="box" type="box" size=".25 .25 .25" pos="0 0 0.5" rgba=".8 .2 .2 1"/>
        </body>

        <!-- 将圆柱体 body 的原点直接设在几何中心，让相机随圆柱体自然移动 -->
        <body pos="10 0 2">
            <freejoint/>
            <geom name="cylinder" type="cylinder" size="2 2" pos="0 0 0" rgba="0.5 0.5 0.5 1"/>
            <!-- 相机放在圆柱体表面，指向盒子，就是我们的“传感器相机” -->
            <camera name="cam_cylinder" mode="fixed" pos="-2 0 -0.5"
                    xyaxes="0 1 0 -0.0995 0 0.995"/>
        </body>

        <!-- 固定相机 -->
        <camera name="cam_scene" mode="fixed" pos="0 -3 1.5" xyaxes="1 0 0 0 0.447 0.894"/>
    </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)

# 低分辨率离屏渲染
RENDER_WIDTH, RENDER_HEIGHT = 160, 120
renderer = mujoco.Renderer(model, RENDER_HEIGHT, RENDER_WIDTH)

# 关闭特效
renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False

cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_cylinder")

# 显示窗口固定，避免 resize 开销
cv2.namedWindow("Camera", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Camera", RENDER_WIDTH, RENDER_HEIGHT)

fps_timer = time.time()
frame_count = 0

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running:
        mujoco.mj_step(model, data)             # 物理 (极快)
        renderer.update_scene(data, camera=cam_id)
        rgb = renderer.render()                 # 获取小分辨率 RGB

        # 计算机视觉处理（在小图上）
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        # ... 你的算法

        # 每 3 帧显示一次，减轻显示负担
        if frame_count % 3 == 0:
            cv2.imshow("Camera", gray)
            if cv2.waitKey(1) & 0xFF == 27:
                break

        frame_count += 1
        if frame_count % 100 == 0:
            elapsed = time.time() - fps_timer
            print(f"FPS: {100 / elapsed:.1f}")
            fps_timer = time.time()

        viewer.sync()

cv2.destroyAllWindows()
