import genesis as gs
import numpy as np

gs.init(backend = gs.cuda)
scene = gs.Scene(show_viewer = True,)
robot = scene.add_entity(gs.morphs.MJCF(file='xml/franka_emika_panda/panda.xml'))
obstacle = scene.add_entity(gs.morphs.Box(pos=(0.5, 0, 0.3), size=(0.1, 0.3, 0.3), fixed=True))
scene.build()

# Define goal configuration
goal_qpos = robot.inverse_kinematics(
    link=robot.get_link("hand"),
    pos=np.array([0.8, 0.0, 0.5]),
)

# Plan collision-free path
path = robot.plan_path(qpos_goal=goal_qpos, num_waypoints=200)

if path is not None:
    initial_dofs_pos = robot.get_dofs_position()
    
    positions = []

    for waypoint in path:
        robot.set_dofs_position(waypoint)
        scene.step()
        ee_pos = robot.get_link("hand").get_pos()
        positions.append(ee_pos)

    for i in range(len(positions) - 1):
        scene.draw_debug_line(start = positions[i], end = positions[i + 1], color = (1, 0, 0), radius = 0.005)

    robot.set_dofs_position(initial_dofs_pos)
    scene.step()
    
# Execute path
for waypoint in path:
    robot.control_dofs_position(waypoint)
    scene.step()
