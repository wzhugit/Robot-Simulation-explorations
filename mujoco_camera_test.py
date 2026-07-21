import cv2
import numpy as np
import mujoco
import mujoco.viewer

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

# 获取相机 ID（就是 worldbody 里的 cam_scene）
cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_cylinder")

if cam_id < 0:
    raise ValueError("Camera not found")

renderer = mujoco.Renderer(model, height=320, width=240)

with mujoco.viewer.launch_passive(model, data) as viewer:
    frame_count = 0
    while viewer.is_running():
        mujoco.mj_step(model,data)

        #更新渲染器（必须在物理步进之后）
        renderer.update_scene(data, camera = cam_id)

        #获取图像
        pixels = renderer.render()

        #OpenCV处理
        bgr = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        cv2.imshow("MuJoCo Camera (gray)", bgr)
        cv2.waitKey(1)

        viewer.sync()
        frame_count += 1
        
cv2.destroyAllWindows()

    

