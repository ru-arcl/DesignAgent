import sys, os, math, numpy as np
sys.path.insert(0, '/app/examples/design_search'); sys.path.insert(0, '/out')
import pyrobotdesign as rd
import tasks, db_terrains
from design_search import make_initial_graph, build_normalized_robot, presimulate, simulate

def make_robot(seq, rules):
    g = make_initial_graph()
    for r in seq:
        m = rd.find_matches(rules[r].lhs, g)
        if m: g = rd.apply_rule(rules[r], g, m[0])
    return build_normalized_robot(g)

def finalize_robot(robot):
    for link in robot.links:
        link.label = ""; link.joint_label = ""
        if link.shape == rd.LinkShape.NONE:
            link.shape = rd.LinkShape.CAPSULE; link.length = 0.1; link.radius = 0.025; link.color = [1.0,0.0,1.0]
        if link.joint_type == rd.JointType.NONE:
            link.joint_type = rd.JointType.FIXED; link.joint_color = [1.0,0.0,1.0]

def step_forward(sim, ridx, seq, task, n):
    if seq is None:
        for _ in range(n): sim.step()
        return
    j = k = 0
    for i in range(n):
        sim.set_joint_targets(ridx, seq[:, j].reshape(-1, 1))
        task.add_noise(sim, i); sim.step()
        k += 1
        if k >= task.interval: j += 1; k = 0
        if j >= seq.shape[1]: break

GF = os.environ["ROBOT_DESIGN_DATA_DIR"] + "designs/grammar_apr30.dot"
rules = [rd.create_rule_from_graph(g) for g in rd.load_graphs(GF)]
FLAT_CHAMP = [0,1,2,3,4,12,16,1,6,18,12,7,12,5,8,8,2,18,8,5]

TASKS = [
    ("Flat", tasks.FlatTerrainTask), ("Ridged", tasks.RidgedTerrainTask), ("Wall", tasks.WallTerrainTask),
    ("FrozenLake", tasks.FrozenLakeTask), ("Gap", tasks.GapTerrainTask), ("Stepped", tasks.SteppedTerrainTask),
    ("Hill", tasks.HillTerrainTask), ("Beams", db_terrains.BeamsTask), ("LooseGravel", db_terrains.LooseGravelTask),
    ("SlipperySlope", db_terrains.SlipperySlopeTask), ("NarrowBridge", db_terrains.NarrowBridgeTask),
    ("BoulderField", db_terrains.BoulderFieldTask),
]
WALK = {"NarrowBridge": 190, "SlipperySlope": 360, "Beams": 430}   # fewer steps where the robot may fall/leave frame
DEF_WALK = 560
CAM = {"BoulderField": (math.pi, -math.pi/6, 2.4)}   # steeper look-down so front boulders don't hide the robot
CAM_DEF = (math.pi, -math.pi/9, 2.0)
ONLY = [x for x in os.environ.get("ONLY", "").split(",") if x]

for name, TaskCls in TASKS:
    if ONLY and name not in ONLY:
        continue
    try:
        task = TaskCls(episode_len=64)
        robot = make_robot(FLAT_CHAMP, rules); finalize_robot(robot)
        try:
            seq, res = simulate(robot, task, 0, 8, 1)
        except Exception as e:
            print(f"SIM_FAIL {name}: {e}", flush=True); seq = None
        sim = rd.BulletSimulation(task.time_step); task.add_terrain(sim)
        pos, _ = presimulate(robot)
        sim.add_robot(robot, pos, rd.Quaterniond(0.0, 0.0, 1.0, 0.0))
        ridx = sim.find_robot_index(robot)
        step_forward(sim, ridx, seq, task, WALK.get(name, DEF_WALK))
        lo = np.zeros(3); hi = np.zeros(3); sim.get_robot_world_aabb(ridx, lo, hi)
        arr = None
        for _ in range(5):                          # recreate the viewer on an empty buffer
            yaw, pitch, dm = CAM.get(name, CAM_DEF)
            v = rd.GLFWViewer()
            v.camera_params.position = 0.5 * (lo + hi)
            v.camera_params.yaw = yaw; v.camera_params.pitch = pitch
            v.camera_params.distance = dm * np.linalg.norm(hi - lo)
            v.update(task.time_step); a = np.asarray(v.render_array(sim))
            del v
            if a.size and a.shape[0] > 0: arr = a[::-1]; break
        if arr is None: print(f"EMPTY {name}", flush=True); continue
        np.save(f"/out/walk_{name}.npy", arr)
        print(f"OK {name} moved_x={hi[0]:.2f} shape={arr.shape}", flush=True)
    except Exception as e:
        print(f"FAIL {name}: {e}", flush=True)
print("DONE")
