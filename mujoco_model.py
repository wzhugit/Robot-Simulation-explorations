import mujoco
import mujoco.viewer
import time

xml = """
<mujoco>
    <compiler inertiafromgeom="true"/>
    <option gravity="0 0 -20" timestep="0.001"/>
    <worldbody>
        <geom name="floor" type="plane" size="20 20 0.05"/>
        
        <!-- 圆柱放在正下方，box 正上方，确保垂直下落碰撞 -->
        <body name="big_cylinder" pos="0 0 1">
            <joint type="free"/>
            <inertial pos="0 0 0" quat="0 0 0 1" mass="30" diaginertia="40 40 40"/>
            <geom type="cylinder" size="1 1" rgba="1 0 0 1"/>
        </body>

        <body name="a_box" pos="0 0 5">
            <joint type="free"/>
            <inertial pos="0 0 0" quat="0 0 0 1" mass="30" diaginertia="40 40 40"/>
            <geom type="box" size="1 1 1" rgba="0 0 1 1"/>
            <site name="touch_site" pos="0 0 -1" type="sphere" size="0.5"/>
        </body>
    </worldbody>

    <sensor>
        <touch name="touch_sensor" site="touch_site"/>
    </sensor>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)

print("nsensor:", model.nsensor)
print("nv:", model.nv)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        mujoco.mj_step(model, data)
        
        print("sensor data:", data.sensordata)
        print("box pos:", data.xpos[2])   # box 的索引是2 (world=0, cylinder=1, box=2)
        print("cyl pos:", data.xpos[1])   # cylinder 的索引是1
        
        viewer.sync()
        time.sleep(0.01)
