#for python 3.13 and genesis 0.3.14
import numpy as np

import genesis as gs

########################## init ##########################
gs.init(backend=gs.cuda)

########################## create a scene ##########################
scene = gs.Scene(
    viewer_options = gs.options.ViewerOptions(
        camera_pos    = (0, -3.5, 2.5),
        camera_lookat = (0.0, 0.0, 0.5),
        camera_fov    = 30,
        res           = (960, 640),
        max_FPS       = 60,
    ),
    sim_options = gs.options.SimOptions(
        dt = 0.01,
    ),
    show_viewer = True,
)

########################## entities ##########################
plane = scene.add_entity(
    gs.morphs.Plane(),
)
robot = scene.add_entity(
    gs.morphs.URDF(
        file  = 'C:\\Users\\jack1\\Desktop\\crawl_robot.urdf',
        pos = (0, 0, 2.05)
    ),
    
)

jnt_names = [
    'fore_right_upper_leg_to_body_joint',
    'fore_right_lower_leg_to_upper_joint',
    'back_right_upper_leg_to_body_joint',
    'back_right_lower_leg_to_upper_joint',
    'fore_left_upper_leg_to_body_joint',
    'fore_left_lower_leg_to_upper_joint',
    'back_left_upper_leg_to_body_joint',
    'back_left_lower_leg_to_upper_joint',
]
dofs_idx = [robot.get_joint(name).dof_idx_local for name in jnt_names]

########################## build ##########################
scene.build()



############ Optional: set control gains ############
# set positional gains
robot.set_dofs_kp(
    kp             = np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000, 100]),
    dofs_idx_local = dofs_idx,
)
# set velocity gains
robot.set_dofs_kv(
    kv             = np.array([450, 450, 350, 350, 200, 200, 200, 10]),
    dofs_idx_local = dofs_idx,
)
# set force range for safety
robot.set_dofs_force_range(
    lower          = np.array([-87, -87, -87, -87, -12, -12, -12, -100]),
    upper          = np.array([ 87,  87,  87,  87,  12,  12,  12,  100]),
    dofs_idx_local = dofs_idx,
)
# Hard reset
for i in range(150):
    if i < 50:
        robot.set_dofs_position(np.array([1, 1, 0, 0, 0, 0, 0, 0.04]), dofs_idx_local = dofs_idx)
    elif i < 100:
        robot.set_dofs_position(np.array([-1, 0.8, 1, -2, 1, 0.5, -0.5, 0.04]), dofs_idx)
    else:
        robot.set_dofs_position(np.array([0, 0, 0, 0, 0, 0, 0, 0]), dofs_idx)

    scene.step()

'''
# PD control
for i in range(1250):
    if i == 0:
        robot.control_dofs_position(
            np.array([1, 1, 0, 0, 0, 0, 0, 0.04]),
            dofs_idx,
        )
    elif i == 250:
        robot.control_dofs_position(
            np.array([-1, 0.8, 1, -2, 1, 0.5, -0.5, 0.04]),
            dofs_idx,
        )
    elif i == 500:
        robot.control_dofs_position(
            np.array([0, 0, 0, 0, 0, 0, 0, 0]),
            dofs_idx,
        )
    elif i == 750:
        # control first dof with velocity, and the rest with position
        robot.control_dofs_position(
            np.array([0, 0, 0, 0, 0, 0, 0, 0])[1:],
            dofs_idx[1:],
        )
        robot.control_dofs_velocity(
            np.array([1.0, 0, 0, 0, 0, 0, 0, 0])[:1],
            dofs_idx[:1],
        )
    elif i == 1000:
        robot.control_dofs_force(
            np.array([0, 0, 0, 0, 0, 0, 0, 0]),
            dofs_idx,
        )
    # This is the control force computed based on the given control command
    # If using force control, it's the same as the given control command
    print('control force:', robot.get_dofs_control_force(dofs_idx))

    # This is the actual force experienced by the dof
    print('internal force:', robot.get_dofs_force(dofs_idx))

    scene.step()
'''
# PD control
print('Start Position Control')

while True:
    robot.control_dofs_position(
            np.array([0.52, 0, 0, 0, 0, 0, 0, 0.04]),
            dofs_idx,
        )
    scene.step()

    robot.control_dofs_position(
            np.array([0, 0.52, 0, 0, 0, 0, 0, 0.04]),
            dofs_idx,
        )

    scene.step()

    
