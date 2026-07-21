#在Dell G7笔记本（i5 8300h+gtx1060）Windows10环境python 3.13 Genesis 0.3.14环境下测试成功；
#在RuiTian-500IRH上的Win11上运行成功，但在Ubuntu 22.04上运行失败，scene闪退：
#解决方案：使用pip3.10卸载opencv-python安装opencv-python-headless并切换到Xorg会话环境
#可以解决在ubuntu上无法在添加仿真摄像头的情况下闪退or不显示场景的问题
import genesis as gs
import cv2
import numpy as np
import matplotlib.pyplot as plt

gs.init(backend = gs.cpu)

scene = gs.Scene(show_viewer = True,
                 rigid_options = gs.options.RigidOptions(dt = 0.01,
                                                         gravity = (0, 0, -9.81),
                                                         ))
plane = scene.add_entity(gs.morphs.Plane(),)

robot = scene.add_entity(gs.morphs.Box(pos = (1,1,1), size = (2, 2, 2), is_free = True),)



camera_sensor = scene.add_sensor(gs.sensors.RasterizerCameraOptions(
        res=(640, 480),
        pos=(1, 1, 1),    # Offset from link frame
        lookat=(0.2, 0.0, 0.0),  # Look direction
        entity_idx=robot.idx,    # Attach to robot
        
    ))

depth_camera = scene.add_sensor(gs.sensors.DepthCamera(
    pattern = gs.sensors.DepthCameraPattern(res = (300, 200),
                                            ),
    entity_idx = robot.idx))

cylinder = scene.add_entity(gs.morphs.Cylinder(pos = (2, 1, 1), radius = 1, height = 1))

scene.build()


for i in range(100):
    scene.step()
    image = camera_sensor.read()
    #edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 10, 250)

    depth = depth_camera.read()
    
    #plt.imshow(image.rgb.cpu())
    #plt.imshow(depth.points.cpu())
    
    #plt.show()
    cv2.imshow('RGB', image.rgb.cpu().numpy())
    cv2.imshow('Depth', depth.points.cpu().numpy())
    cv2.waitKey(0)
