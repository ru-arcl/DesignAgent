# DesignArena — the 12-terrain suite

Twelve RoboGrammar-compatible terrains used by the DesignArena benchmark. Each is a
`ForwardSpeedTask` (Bullet simulator; `x` forward, `y` up, `z` lateral) whose
`add_terrain(sim)` builds the scene; the robot is scored by forward-locomotion reward
under the same MPC controller.

| # | Terrain | Source | Task class |
|---|---------|--------|------------|
| 1 | Flat          | RoboGrammar | `FlatTerrainTask`   (RoboGrammar `tasks.py`) |
| 2 | Ridged        | RoboGrammar | `RidgedTerrainTask` |
| 3 | Wall          | RoboGrammar | `WallTerrainTask`   |
| 4 | FrozenLake    | RoboGrammar | `FrozenLakeTask`    |
| 5 | Gap           | RoboGrammar | `GapTerrainTask`    |
| 6 | Stepped       | RoboGrammar | `SteppedTerrainTask`|
| 7 | Hill          | RoboGrammar code | `HillTerrainTask`   |
| 8 | Beams         | RoboMorph (ported) | `BeamsTask`         (`db_terrains.py`) |
| 9 | Loose Gravel  | DesignArena (new)  | `LooseGravelTask`   |
| 10 | Slippery Slope | DesignArena (new) | `SlipperySlopeTask` |
| 11 | Narrow Bridge | DesignArena (new)  | `BalanceBeamTask`   |
| 12 | Boulder Field | DesignArena (new)  | `BoulderFieldTask`  |

- Terrains **1–7** are RoboGrammar's own tasks, already defined in
  `RoboGrammar/examples/design_search/tasks.py`. Terrains 1–6 appear in the RoboGrammar paper, and
  Hill is only in its released code.
- Terrains **8–12** are added here in [`db_terrains.py`](db_terrains.py) (subclasses of
  RoboGrammar's `ForwardSpeedTask`). `Beams` is a Bullet port of RoboMorph's overhead-beam
  terrain (RoboMorph uses MuJoCo/MJX; exact parameters are not published, so this is a
  faithful re-implementation of the concept). `Loose Gravel`, `Slippery Slope`,
  `Narrow Bridge`, and `Boulder Field` are new. (Terrain 11 is named *Narrow Bridge*; its
  class is still called `BalanceBeamTask` for backward compatibility with existing logs.)

## Rendering the gallery
`render_terrain_gallery.py` runs each terrain in the simulator, walks a robot forward with
the MPC controller (`simulate`), and captures a frame per terrain. Run it inside the
RoboGrammar container (`robogrammar.sif`) with an X display, e.g.:

```bash
singularity exec --bind $PWD:/out --bind $PWD/RoboGrammar/data:/app/data robogrammar.sif \
  bash -lc 'export DISPLAY=:77 ROBOT_DESIGN_DATA_DIR=/app/data/; \
            cd /app/examples/design_search; python3 /out/terrains/render_terrain_gallery.py'
```

![12-terrain gallery](terrain12_gallery.png)
