import genesis as gs
import numpy as np

gs.init(backend = gs.cuda)

scene = gs.Scene(show_viewer = True,
                 viewer_options = gs.options.ViewerOptions(max_FPS = 60,),
                 sim_options = gs.options.SimOptions(dt = 0.02, ),
                 #vis_options = gs.options.VisOptions(ambient_light = (0, 0.7, 0),)
                 )

plane = scene.add_entity(gs.morphs.Plane(),)

big_box = scene.add_entity(gs.morphs.Box(pos = (0, 0, 1), size = (2, 2, 2)))

small_box = scene.add_entity(gs.morphs.Box(pos = (1.25, 0, 1.5), size = (0.5, 0.5, 0.5)))

scene.build()

small_box_handle = small_box.base_link
                                                                                                                                         
link_small_box = np.array([small_box_handle.idx], dtype = gs.np_int)
                                                                                                                                         
link_big_box = np.array([big_box.base_link.idx], dtype = gs.np_int)

scene.sim.rigid_solver.add_weld_constraint(link_small_box[0], link_big_box[0])

for k in range(1000):
    for t in range(20):
        scene.step()
    scene.sim.rigid_solver.delete_weld_constraint(link_small_box[0], link_big_box[0])
    for t in range(20):
        scene.step()
    scene.sim.rigid_solver.add_weld_constraint(link_small_box[0], link_big_box[0])
