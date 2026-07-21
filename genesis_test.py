import genesis as gs

gs.init(backend = gs.cuda)

scene = gs.Scene(show_viewer = False,
                 sim_options = gs.options.SimOptions(dt = 0.01, gravity = (0,  0, -9.81)),
                 vis_options = gs.options.VisOptions(show_world_frame = True, show_link_frame = True, plane_reflection = True),
                 renderer = gs.renderers.Rasterizer(),)

plane = scene.add_entity(gs.morphs.Plane(pos = (0, 0, 0), normal = (0, 0, 1), collision = False),)


#cube = scene.add_entity(gs.morphs.Box(size = (2, 3, 4), pos = (0, 0, 6), quat = (0, 0, 0, 1), is_free = True, collision = True),
#                        material = gs.materials.Rigid(rho = 1000, friction = 0.3))

#mesh = scene.add_entity(gs.morphs.Mesh(file='C:\\Users\\jack1\\Desktop\\obstacle.obj'))
#mesh = scene.add_entity(gs.morphs.Mesh(file='C:\\Users\\jack1\\Desktop\\block.obj', pos = (0, 0, 10), quat = (0, 0, 0, 1), collision = False),
#                        material = gs.materials.Rigid(rho = 0.1))
cube2 = scene.add_entity(gs.morphs.Box(size = (2, 3, 4), pos = (0, 0, 5), quat = (0, 0, 0, 1), is_free = True, collision = False),)

scene.build()

for i in range(100):
    scene.step()
