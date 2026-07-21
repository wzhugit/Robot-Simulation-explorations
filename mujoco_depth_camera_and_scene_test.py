import mujoco
import numpy as np
import cv2

import mujoco.viewer

# XML 字符串（使用 targetbody 模式）
xml_string = """
<mujoco>
  <worldbody>
    <light name="light" pos="0 0 2"/>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.8 0.8 0.8 1"/>
    <body name="box" pos="0 0 0.5">
      <joint name="box_joint" type="free"/>
      <geom name="box_geom" type="box" size="0.2 0.2 0.2" rgba="1 0 0 1"/>
    </body>
    <!-- 相机：对准盒子 -->
    <camera name="depth_cam" pos="0.5 -0.5 0.8" mode="targetbody" target="box"/>
  </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(xml_string)
data = mujoco.MjData(model)

# 获取相机 ID
cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, 'depth_cam')

# 创建渲染器（不指定相机，稍后手动设置）
renderer = mujoco.Renderer(model, height=480, width=640)

steps = 2000

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        for i in range(steps):
            mujoco.mj_step(model, data)
            
            if i % 10 == 0:
                # 更新场景，指定使用哪个相机
                renderer.update_scene(data)
                # 方法1：直接设置渲染器的相机属性
                renderer.camera = cam_id  # 关键：告诉渲染器使用哪个相机
                
                # 启用深度渲染
                renderer.enable_depth_rendering()
                renderer.update_scene(data)  # 模式切换后重新更新
                depth = renderer.render()
                renderer.disable_depth_rendering()
                
                # 调试：打印深度范围
                if i % 100 == 0:
                    print(f"Depth: min={depth.min():.3f}, max={depth.max():.3f}, mean={depth.mean():.3f}")
                
                # 可视化深度
                if depth.max() > 0:
                    depth_norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
                    depth_vis = depth_norm.astype(np.uint8)
                    depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
                    cv2.imshow("Depth", depth_color)
                    
                    # 同时显示 RGB 确认相机视角
                    renderer.disable_depth_rendering()  # 先关闭深度
                    renderer.update_scene(data)
                    rgb = renderer.render()
                    
                    cv2.imshow("RGB", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                else:
                    print("Warning: Depth image is empty")
                
                if cv2.waitKey(1) & 0xFF == 27:
                    break

                viewer.sync()

cv2.destroyAllWindows()
