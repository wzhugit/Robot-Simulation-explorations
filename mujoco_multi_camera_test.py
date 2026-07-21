import mujoco
import mujoco.viewer
import numpy as np
import cv2

# ===================== 1. 内联XML模型（字符串读取） =====================
# 定义3个不同视角的相机 + 简单参照物（地面+方块），方便验证视角差异
xml_str = """
<mujoco>
  <option gravity="0 0 -9.81"/>
  <worldbody>
    <!-- 地面 -->
    <geom name="floor" type="plane" size="5 5 0.1" rgba="0.8 0.8 0.8 1"/>
    
    <!-- 参照物：彩色立方体 -->
    <body name="box" pos="0 0 1">
      <freejoint/>
      <geom type="box" size="0.3 0.3 0.3" rgba="0.8 0.2 0.2 1"/>
    </body>

    <!-- 相机1：正前方视角 -->
    <camera name="cam_front" pos="0 -3 1.2" xyaxes="1 0 0 0 0.447 0.894"/>
    
    <!-- 相机2：左侧视角 -->
    <camera name="cam_left" pos="-3 0 1.2" xyaxes="0 -1 0 0 0.447 0.894"/>
    
    <!-- 相机3：正俯视视角 -->
    <camera name="cam_top" pos="0 0 4" xyaxes="1 0 0 0 -1 0"/>
  </worldbody>
</mujoco>
"""

# 从字符串加载模型
model = mujoco.MjModel.from_xml_string(xml_str)
data = mujoco.MjData(model)

# ===================== 2. 配置多相机 =====================
# 所有相机名称，必须与XML中一一对应
camera_names = ["cam_front", "cam_left", "cam_top"]
# 单渲染器复用（多RGB相机无需创建多个Renderer，切换即可，内存更优）
renderer = mujoco.Renderer(model, height=240, width=320)

# ===================== 3. 仿真+采集循环 =====================
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        mujoco.mj_step(model, data)

        # 逐个相机采集RGB图像
        frame_list = []
        for cam_name in camera_names:
            # 切换到当前相机
            renderer.update_scene(data, camera=cam_name)
            # 渲染RGB图 (H, W, 3) uint8
            rgb = renderer.render()
            # RGB -> BGR 适配OpenCV显示
            img_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            # 在画面上标注相机名称
            cv2.putText(img_bgr, cam_name, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            frame_list.append(img_bgr)

        # 横向拼接所有相机画面
        combined = np.hstack(frame_list)
        cv2.imshow("Multi RGB Cameras", combined)

        # ESC键退出
        if cv2.waitKey(1) & 0xFF == 27:
            break

        viewer.sync()

# 清理资源
renderer.close()
cv2.destroyAllWindows()
