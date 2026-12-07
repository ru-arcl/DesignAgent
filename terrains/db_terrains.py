"""DesignBench extra terrains as runnable ForwardSpeedTask subclasses (Bullet).
Beams (RoboMorph-style), Loose Gravel, Slippery Slope, Narrow Bridge (class name
BalanceBeamTask, kept for log compatibility), Boulder Field."""
import math
import numpy as np
import pyrobotdesign as rd
from tasks import ForwardSpeedTask

Q0 = rd.Quaterniond(1.0, 0.0, 0.0, 0.0)


class BeamsTask(ForwardSpeedTask):
    """Flat ground with overhead cross-beams that penalise tall/upright morphologies."""
    def __init__(self, **kw):
        super().__init__(**kw)
        self.floor = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [20.0, 1.0, 10.0])
        self.beam = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [0.12, 0.08, 10.0]); self.beam.color = [0.40, 0.37, 0.34]

    def add_terrain(self, sim):
        sim.add_prop(self.floor, [0.0, -1.0, 0.0], Q0)
        for i in range(12):
            sim.add_prop(self.beam, [2.0 * i + 0.5, 0.42, 0.0], Q0)


class LooseGravelTask(ForwardSpeedTask):
    """Rough footing: many small static blocks strewn over the ground."""
    def __init__(self, seed=0, **kw):
        super().__init__(**kw); self.seed = seed
        self.floor = rd.Prop(rd.PropShape.BOX, 0.0, 0.75, [20.0, 1.0, 10.0]); self.floor.color = [0.54, 0.48, 0.41]
        self.specs = []
        for s, count, col in [(0.035, 260, [0.76, 0.68, 0.56]), (0.06, 130, [0.66, 0.56, 0.43]), (0.09, 60, [0.51, 0.41, 0.31])]:
            p = rd.Prop(rd.PropShape.BOX, 0.0, 0.75, [s, s, s]); p.color = col
            self.specs.append((p, s, count))

    def add_terrain(self, sim):
        rng = np.random.RandomState(self.seed)
        sim.add_prop(self.floor, [0.0, -1.0, 0.0], Q0)
        for p, s, count in self.specs:
            for _ in range(count):
                sim.add_prop(p, [rng.uniform(-2.0, 20.0), s * 0.5, rng.uniform(-1.2, 1.2)], Q0)


class SlipperySlopeTask(ForwardSpeedTask):
    """Uphill incline with low friction (icy) -- grip and climb at once."""
    def __init__(self, angle_deg=10.0, mu=0.5, **kw):
        super().__init__(**kw)
        # friction mu must exceed tan(angle_deg) (~0.25 at 14 deg) so a well-gripped
        # design can climb rather than slide backward; kept below the normal ground
        # friction (0.5) so the surface is still distinctly slippery/challenging.
        self.floor = rd.Prop(rd.PropShape.BOX, 0.0, mu, [24.0, 1.0, 10.0]); self.floor.color = [0.78, 0.90, 1.0]
        self.angle = math.radians(angle_deg)

    def add_terrain(self, sim):
        th = self.angle
        sim.add_prop(self.floor, [0.0, -1.0, 0.0], rd.Quaterniond(math.cos(th / 2), 0.0, 0.0, math.sin(th / 2)))


class BalanceBeamTask(ForwardSpeedTask):
    """Narrow railed bridge: a convex 'log' walkway flanked by two guardrails set close together,
    so the channel between them CONSTRAINS THE ROBOT'S WIDTH -- a design must be narrow enough to
    fit between the rails to walk forward, a challenge dimension none of the other terrains impose.
    The rails and a large high-friction catch-floor below also remove the forward-velocity reward
    hacks: a design cannot slide sideways out of the channel, nor drive off an edge and free-fall
    (the sticky floor catches it and arrests forward motion), so a faller earns far less (~5) than
    a real narrow beam-walker, not the 9+ of the old open-pit version.
    """
    def __init__(self, hw=0.45, R=0.42, n=15, rail_gap=0.08, rail_h=0.25, **kw):
        super().__init__(**kw)  # horizon=16 (base default), consistent with all terrains
        self.pit = rd.Prop(rd.PropShape.BOX, 0.0, 1.0, [400.0, 1.0, 400.0]); self.pit.color = [0.58, 0.55, 0.51]
        # tall-ish guardrails just outside the (narrow) beam edges: the inner faces sit at
        # z = +/-(hw+rail_gap), so the free width the robot must fit through is ~2*(hw+rail_gap).
        self.rail = rd.Prop(rd.PropShape.BOX, 0.0, 1.0, [20.0, rail_h, 0.12]); self.rail.color = [0.42, 0.30, 0.22]
        self.hw = hw; self.rail_gap = rail_gap; self.rail_h = rail_h
        self.planks = []
        for k in range(n):
            z = -hw + (k + 0.5) * (2.0 * hw / n)
            frac = max(0.0, 1.0 - (z / hw) ** 2) ** 0.5
            h = 0.55 + R * frac
            p = rd.Prop(rd.PropShape.BOX, 0.0, 0.7, [20.0, h / 2.0, hw / n * 1.08]); p.color = [0.71, 0.66, 0.57]
            self.planks.append((p, z, -0.9 + h / 2.0))

    def add_terrain(self, sim):
        sim.add_prop(self.pit, [0.0, -2.0, 0.0], Q0)
        rz = self.hw + self.rail_gap + 0.06          # rail centre z (0.06 = half rail thickness)
        ry = 0.35 - self.rail_h                       # rail centre y so its top sits ~0.35 (above the crown)
        sim.add_prop(self.rail, [0.0, ry, rz], Q0)                         # right guardrail
        sim.add_prop(self.rail, [0.0, ry, -rz], Q0)                        # left guardrail
        for p, z, cy in self.planks:
            sim.add_prop(p, [0.0, cy, z], Q0)


class BoulderFieldTask(ForwardSpeedTask):
    """Clamber over a field of large irregular blocks."""
    def __init__(self, seed=1, **kw):
        super().__init__(**kw); self.seed = seed
        self.floor = rd.Prop(rd.PropShape.BOX, 0.0, 0.75, [20.0, 1.0, 10.0]); self.floor.color = [0.55, 0.52, 0.47]
        self.specs = []
        for s, count, col in [(0.14, 42, [0.54, 0.51, 0.47]), (0.22, 24, [0.45, 0.42, 0.38]), (0.32, 12, [0.36, 0.33, 0.30])]:
            p = rd.Prop(rd.PropShape.BOX, 0.0, 0.75, [s, s, s]); p.color = col
            self.specs.append((p, s, count))

    def add_terrain(self, sim):
        rng = np.random.RandomState(self.seed)
        sim.add_prop(self.floor, [0.0, -1.0, 0.0], Q0)
        for p, s, count in self.specs:
            for _ in range(count):
                sim.add_prop(p, [rng.uniform(1.6, 20.0), s * 0.7, rng.uniform(-1.3, 1.3)], Q0)  # clear the spawn zone

