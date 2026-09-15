import genesis as gs
import numpy as np
import cv2
import math

gs.init(backend=gs.gpu, logging_level='warning')

scene = gs.Scene(
    show_viewer=True,
    sim_options=gs.options.SimOptions(dt=0.02, gravity=(0, 0, -9.81)),
    viewer_options = gs.options.ViewerOptions(res = (640, 480),),
)

scene.add_entity(gs.morphs.Plane())

# ==================== 平面六旋翼无人机 ====================
drone = scene.add_entity(
    morph=gs.morphs.Drone(
        file="E:\\hexacopter.urdf",   # 指向新的平面六旋翼 URDF
        propellers_link_names=(
            'prop0_link', 'prop1_link', 'prop2_link',
            'prop3_link', 'prop4_link', 'prop5_link'
        ),
        propellers_spin=(1, -1, 1, -1, 1, -1),  # 相邻反桨
        pos=(0.0, 0.0, 1.0),
    ),
)

cube = scene.add_entity(gs.morphs.Box(
    pos=(0.0, 0.0, 0.125),
    size=(0.5, 0.5, 0.25),
    collision=True,
    is_free=False,
))

camera = scene.add_sensor(gs.sensors.RasterizerCameraOptions(
    res=(512, 512), entity_idx=drone.idx
))

scene.build()

# ==================== 动态计算悬停 RPM ====================
# 总质量 = base(1.2) + arms(0.06*6) + props(0.015*6) = 1.65 kg
total_mass = 1.2 + 0.06 * 6 + 0.015 * 6

kf = 5.0e-8          # 与 URDF <properties> 一致
g = 9.81
n_props = 6

hover_rpm = math.sqrt((total_mass * g) / (n_props * kf))
max_rpm = hover_rpm * 1.8

print(f"[INFO] Total mass      : {total_mass:.3f} kg")
print(f"[INFO] Calculated hover: {hover_rpm:.1f} RPM")
print(f"[INFO] Max RPM         : {max_rpm:.1f} RPM")


# 兼容 0.3.14 / 0.4.x+ 的 API 名称
def set_drone_rpm(drone, rpms):
    if hasattr(drone, "set_propellers_rpm"):
        drone.set_propellers_rpm(rpms)   # 0.4.5+
    else:
        drone.set_propellels_rpm(rpms)   # 0.3.14 / 0.4.3


# ==================== 主循环 ====================
for k in range(2000):
    rpms = [hover_rpm] * 6

    # 示例动作：轻微差速，产生滚转
    rpms[0] += 60
    rpms[3] += 60
    rpms = np.clip(rpms, 0, max_rpm)

    # 1. 设置 RPM
    set_drone_rpm(drone, rpms)

    # 2. 手动更新螺旋桨的视觉几何体，触发旋转动画
    drone.update_propeller_vgeoms()

    # 3. 推进仿真
    scene.step()


    rgb = camera.read().rgb.cpu().numpy()
    if rgb.dtype != np.uint8:
        rgb = (rgb * 255).astype(np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imshow('Drone View', bgr)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cv2.destroyAllWindows()
