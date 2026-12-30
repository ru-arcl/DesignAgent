<h1 align="center">DesignAgent</h1>
<p align="center"><b>Efficient and Adaptive Search Framework for Robot Morphology Design</b></p>
<p align="center">AAAI 2027</p>

<p align="center">
  <a href="https://ru-arcl.github.io/DesignAgent/"><img src="https://img.shields.io/badge/Project-Page-1e3a8a"></a>
  <a href="https://arxiv.org/abs/2612.25718"><img src="https://img.shields.io/badge/arXiv-2612.25718-b31b1b"></a>
  <img src="https://img.shields.io/badge/Venue-AAAI%202027-f97316">
</p>

Litao Liu, Pengfei Yi, Enze Yuan, Zilin Yuan, Haoran Du, Ishaan Myrie, Yifan Han, Wenbo Yu, Xiyu Ke, Jingjin Yu

DesignAgent is a model-agnostic agentic search framework that separates strategic reasoning from
low-level design operations: at each iteration an LLM forms a testable design hypothesis and picks a
typed search action (craft / refine / recombine), while grammar-aware tools generate, validate and
evaluate the candidates. **DesignArena** extends RoboGrammar to twelve terrains with a shared grammar,
controller and evaluation budget. Videos and results are on the
[project page](https://ru-arcl.github.io/DesignAgent/).

## Citation

```bibtex
@inproceedings{liu2027designagent,
  title     = {{DesignAgent}: Efficient and Adaptive Search Framework for
               Robot Morphology Design},
  author    = {Liu, Litao and Yi, Pengfei and Yuan, Enze and Yuan, Zilin and
               Du, Haoran and Myrie, Ishaan and Han, Yifan and Yu, Wenbo and
               Ke, Xiyu and Yu, Jingjin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

---

# Code guide

This package contains the DesignAgent agent, which designs RoboGrammar robot morphologies, and the
12-terrain DesignArena benchmark it runs on.

Everything is included except the **model weights** (downloaded from HuggingFace) and the **container
image** (~650 MB, built from the definition file included here). Both are covered step by step below.

---

## 1. Package layout

```
.
├── README.md                     this file
├── LICENSE_AND_THIRD_PARTY.md    licence of the included third-party code
├── requirements.txt              host-side Python environment (the LLM server)
│
├── design_agent.py               THE AGENT: hypothesis -> action -> local search -> archive loop
├── llm_optimizer.py              evaluator + grammar plumbing + terrain mounting (imported by the agent)
├── run.sh                        runs design_agent.py (or any python command) inside the container
├── smoke_test.sh                 4-step environment check, run this first
│
├── .py38_polyfill/               argparse backport so the agent runs on the container's Python 3.8
│   └── sitecustomize.py
│
├── terrains/                     the 5 new DesignArena terrains
│   ├── db_terrains.py            BeamsTask, LooseGravelTask, SlipperySlopeTask, NarrowBridgeTask, BoulderFieldTask
│   ├── render_terrain_gallery.py renders the 12-terrain figure
│   └── README.md                 the 12-terrain table (7 from RoboGrammar's code + 5 new)
│
├── RoboGrammar/                  the physics/grammar backend (MIT, upstream, lightly extended)
│   ├── robogrammar.def           Singularity/Apptainer definition -> builds the evaluator image
│   ├── Dockerfile                upstream Docker path (use --build-arg BENCHMARK=true)
│   ├── fetch_extern.sh           clones the 7 third-party submodules at pinned commits
│   ├── CMakeLists.txt, core/, examples/{design_search,python_bindings,rule_viewer}/, data/
│   ├── eval_rule_seq.py          standalone "rule sequence -> reward" helper
│   └── LICENSE                   MIT
│
└── valuefn/                      the learned experience gate
    ├── vf_gate.py, vf_features.py     numpy-only inference (runs inside the container)
    ├── valuefn_np.npz, tmeans.json    the trained 5-model ensemble, exported to numpy
    ├── good_recipe.json               optional structural prior
    ├── dataset.jsonl.gz               40,489 (rule sequence, terrain, reward) training rows
    └── aggregate.py, train_valuefn*.py, export_npz.py, good_design_analysis.py
```

---

## 2. Prerequisites

### 2.1 Hardware

| | Minimum | What we used |
|---|---|---|
| CPU | 8 cores free for the MPC evaluator | 64-core machine, `--mpc-procs 8` |
| RAM | 16 GB (container build peaks higher) | 512 GB |
| GPU | **only for a live language model.** One card with ≥ 64 GB to hold `gemma-4-31b-it` in bf16. Not needed when a run is replayed from its `--llm-cache` | 1× NVIDIA RTX PRO 6000 Blackwell (96 GB) |
| Disk | ~20 GB for the container build, plus the model weights (~62 GB for a 31B bf16 checkpoint) | |

The language model and the physics evaluator are completely decoupled: the agent talks to the
model over HTTP. You can serve the model on one machine and run the agent on another.

### 2.2 Software — reference environment

The environment we tested:

**Host**

| Component | Version |
|---|---|
| OS | Ubuntu 24.04.4 LTS, kernel 6.17.0-35 |
| NVIDIA driver | 580.126.20 (open kernel module) |
| Container runtime | Singularity CE 4.1.4 |
| Python (LLM serving venv) | 3.10.19 |
| vLLM | 0.24.0 |
| PyTorch (pulled in by vLLM) | 2.11.0+cu130 |
| transformers | 5.13.0 |
| NumPy (host) | 2.2.6 |

**Inside the container** (built by `RoboGrammar/robogrammar.def`)

| Component | Version |
|---|---|
| OS | Ubuntu 20.04 |
| Python | 3.8.10 |
| NumPy | 1.23.3 |
| SciPy | 1.9.1 |
| numpy-quaternion | 2022.4.2 |
| `pyrobotdesign` | compiled from source during the image build |

### 2.3 The two-Python split — read this, it is the number one thing people trip on

There are **two separate Python environments** and they never mix.

```
   HOST                                     CONTAINER (robogrammar.sif)
   Python 3.10 + vLLM + CUDA                Python 3.8 + numpy 1.23 + pyrobotdesign
   ─────────────────────────                ─────────────────────────────────────
   serves gemma-4-31b-it   <—— HTTP ——>     design_agent.py  (the agent itself)
   on http://localhost:8000/v1              llm_optimizer.py (the MPC evaluator)
                                            terrains/db_terrains.py
```

* **The agent runs INSIDE the container**, not on the host. `run.sh` bind-mounts this
  package into the container and executes `design_agent.py` there. That is the only way to import
  the compiled `pyrobotdesign` bindings.
* The agent code targets Python 3.8 (it uses `from __future__ import annotations` throughout). Its
  single Python 3.9+ dependency, `argparse.BooleanOptionalAction`, is back-ported by
  `.py38_polyfill/sitecustomize.py`, which is injected via `PYTHONPATH` — this is why
  `run.sh` sets `PYTHONPATH=$ROOT/.py38_polyfill:...`. If you see
  `AttributeError: module 'argparse' has no attribute 'BooleanOptionalAction'`, that `PYTHONPATH`
  entry got lost.
* **Do not** try to `pip install vllm` inside the container, and **do not** try to run
  `design_agent.py` with the host's Python 3.10 — `pyrobotdesign` is a Python 3.8 extension module.
* `requirements.txt` describes the HOST environment only. The container's dependencies are pinned by
  `RoboGrammar/requirements.benchmark.txt` and installed automatically during the image build.

---

## 3. Environment installation, step by step

### 3.1 Get a container runtime

**Option A — Apptainer (recommended; the community successor to Singularity).**
On Debian/Ubuntu, no root needed for the build itself, but installing the runtime does need root:

```bash
# Ubuntu 22.04 / 24.04
sudo add-apt-repository -y ppa:apptainer/ppa
sudo apt update
sudo apt install -y apptainer
apptainer --version
```

If you cannot install packages at all, Apptainer also publishes a **static, unprivileged** binary
release (`apptainer-*-static.tar.gz` on its GitHub releases page) that you can unpack into
`$HOME/bin` and put on your `PATH`. Our host used Singularity CE 4.1.4, installed by the system
administrator; every command below works identically with `apptainer` in place of `singularity`
(set `CONTAINER_RUNTIME=apptainer`).

**Option B — Docker.** If you already have Docker, use the upstream `RoboGrammar/Dockerfile`
(section 3.3). `run.sh` supports `CONTAINER_RUNTIME=docker`.
Note: we had no Docker on our host, so the Docker path is provided as a convenience and was
**not** exercised end-to-end by us; the Singularity path is the tested one.

**Building without root.** Our host had neither root nor `fakeroot`. Singularity/Apptainer can build
from a definition file unprivileged if a static `proot` binary is on `PATH`
(<https://proot-me.github.io/>, single static binary, just drop it in `$HOME/bin`). The definition
file has comments explaining the two workarounds this made necessary (no `xorg-dev` meta-package,
GLFW forced to the X11 backend).

### 3.2 Fetch the third-party C++ dependencies

RoboGrammar builds against seven third-party libraries that are ordinary git submodules upstream.
They are ~240 MB of unmodified third-party source and are therefore **not** shipped here. Clone them
at the exact commits we built from:

```bash
cd <this package>
bash RoboGrammar/fetch_extern.sh      # bullet3, glfw, eigen, PEGTL, lodepng, tinyxml2, pybind11
```

(Two further dependencies, `extern/args` and `extern/ThreadPool`, are vendored directly by upstream
and *are* included here, with their licences.)

### 3.3 Build the evaluator image

**Singularity / Apptainer:**

```bash
cd <this package>
export SINGULARITY_CACHEDIR=$PWD/.sing_cache TMPDIR=$PWD/.sing_tmp   # keep /tmp from filling up
mkdir -p "$SINGULARITY_CACHEDIR" "$TMPDIR"
singularity build robogrammar.sif RoboGrammar/robogrammar.def        # or: apptainer build ...
```

The `%files` source path in the definition file is **relative to your current working directory**, so
run the build from the package root. The build:

1. pulls `ubuntu:20.04`,
2. `apt-get install`s the compiler, CMake, and the X11 dev libraries GLFW needs,
3. compiles Bullet + GLFW + the RoboGrammar core + the `pyrobotdesign` pybind11 bindings with
   `make -j$(nproc)`,
4. `pip install`s `RoboGrammar/requirements.benchmark.txt` (numpy/scipy/quaternion, no PyTorch).

**Expect 30–60 minutes** on 8–16 cores; Bullet dominates. The result is a ~650 MB `robogrammar.sif`.
Build it once; every run reuses it.

**Docker:**

```bash
cd <this package>
bash RoboGrammar/fetch_extern.sh
docker build --build-arg BENCHMARK=true -t robogrammar:latest RoboGrammar/
export CONTAINER_RUNTIME=docker ROBOGRAMMAR_IMAGE=robogrammar:latest
```

`--build-arg BENCHMARK=true` selects the light dependency set (no PyTorch), which is all the MPC
evaluator needs.

### 3.4 What gets bind-mounted

`run.sh` mounts **this package directory** into the container at the same absolute path
and sets:

| Variable | Value | Why |
|---|---|---|
| `DESIGNBENCH_ROOT` | the package root | so `llm_optimizer.py` can find `terrains/` and `valuefn/` |
| `PYTHONPATH` | `$DESIGNBENCH_ROOT/.py38_polyfill:/app/build/examples/python_bindings:/app/examples/design_search` | polyfill (host side) + compiled bindings and `tasks.py` (container side) |
| `ROBOT_DESIGN_DATA_DIR` | `/app/data/` | where RoboGrammar looks for the grammar and meshes |

`/app` is the RoboGrammar tree *inside* the image. The package on the host is mounted at its own path
and never overwrites `/app`.

### 3.5 Host Python environment (only needed to serve a model live)

```bash
python3.10 -m venv .venv-llm
. .venv-llm/bin/activate
pip install -U pip
pip install -r requirements.txt        # vllm==0.24.0 (pulls its own torch build)
```

**vLLM ≥ 0.24 is mandatory.** Earlier releases do not recognise the 2026 model architectures
(`gemma-4`, `qwen3.5-moe`, `gpt-oss`, ...) and abort at load time with
`Model architecture ... is not supported`. Let pip resolve PyTorch through vLLM; do not install a
torch build first.

**CUDA / driver.** vLLM ships CUDA in its wheels, so you only need an NVIDIA **driver** new enough
for the CUDA runtime the wheel was built against (ours: driver 580.126.20 with CUDA 13.0 wheels; any
driver ≥ 550 works with the CUDA 12.x wheels). No system CUDA toolkit is required. **Do not** install
or change GPU drivers just for this package.

### 3.6 Model weights

```bash
. .venv-llm/bin/activate
huggingface-cli download <gemma-4-31b-it repository id> --local-dir ./models/gemma-4-31b-it
```

`gemma-4-31b-it` is a gated Gemma release: accept the licence on its HuggingFace model page and
`huggingface-cli login` first. In bf16 the checkpoint is ~62 GB on disk and needs a single GPU with
≥ 64 GB (we used a 96 GB card at `--gpu-memory-utilization 0.85`).

Serve it with:

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve ./models/gemma-4-31b-it \
    --served-model-name gemma-4-31b-it \
    --port 8000 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 16384 \
    --trust-remote-code
```

Loading a 31B bf16 checkpoint takes about 5 minutes. Wait until
`curl -s http://localhost:8000/v1/models` lists `gemma-4-31b-it` before starting the agent.

> The `--served-model-name` must match the `--model` the agent sends, because the model name is part
> of the request body and therefore part of the LLM cache key.

> When you stop the server, send **SIGTERM to the whole process group**, never `SIGKILL`: a killed
> vLLM leaves an orphaned engine-core subprocess holding GPU memory.

### 3.7 Smoke test — do this before any multi-hour run

```bash
cd <this package>
bash smoke_test.sh
```

It checks, in about a minute plus one simulation:

1. a container runtime and `python3` are on `PATH`, and `robogrammar.sif` exists;
2. `pyrobotdesign`, `tasks` and `design_search` import inside the container
   (prints `PYTHON 3.8.10`, `NUMPY 1.23.3`);
3. **all 12 DesignArena terrains resolve** — 7 from RoboGrammar's own `tasks.py` plus the 5 mounted
   from `terrains/db_terrains.py` (prints `TERRAINS_FOUND 12 / 12`);
4. one deterministic MPC evaluation of a fixed reference design on `FlatTerrainTask`
   (`--no-noise --opt-seed 0`), compared with a stored reference value.

Step 4 exercises the grammar, the graph construction, the Bullet simulation and the MPPI controller,
and the evaluator is deterministic, so the comparison is exact. If it disagrees, fix the build before
any longer run: a different `pyrobotdesign` build changes every reward.

---

## 4. Running DesignAgent

### 4.1 One run

Serve a model (section 3.6), then run the agent inside the container through `run.sh`, which passes
its arguments to `design_agent.py`. Search settings default to the paper's hyperparameter appendix
(budget 500, 100 iterations, 5 local-search rounds of 6 neighbors), so a run needs only the terrain,
the model and a run name:

```bash
bash run.sh --task FlatTerrainTask \
  --model gemma-4-31b-it --llm-base-url http://localhost:8000/v1 --max-tokens 4096 \
  --no-noise --opt-seed 0 --explore-seed 0 --llm-seed 0 \
  --output-root work/runs --run-name gemma4_flat_s0 \
  --llm-cache work/cache_gemma4_flat_s0 --eval-log work/runs/gemma4_flat_s0/mpc_evals.jsonl
```

Everything else is switched by flags:

| Flag | Meaning |
|---|---|
| `--mode` | `designagent` (default) or `robomorph-style`, the RoboMorph-style re-prompting baseline on the same grammar and evaluator |
| `--gate on` | enable the experience gate (section 5); `--gate-preset` picks its settings |
| `--task` | terrain class name, any of the 12 in section 6 |
| `--model`, `--llm-base-url` | backbone and its OpenAI-compatible endpoint (section 7) |
| `--budget` | cap on charged MPC evaluations |
| `--iterations` | cap on agent iterations. The run stops at whichever of budget or iterations is reached first |
| `--ls-rounds` | at most this many hill-climbing rounds per iteration; a round that fails to improve stops the local search early |
| `--neighbors` | neighbors generated per local-search round |
| `--ablate` | remove typed actions, e.g. `refine` or `recomb` |
| `--max-rule-seq-len` | grammar derivations are capped at this many rule applications |
| `--no-noise --opt-seed 0` | makes the physics evaluator deterministic: actuator force/torque noise is switched off and the MPPI sampler is seeded |
| `--explore-seed`, `--llm-seed` | seed the agent's mutation/recombination RNG and the LLM sampler |
| `--llm-cache DIR` | memoises completions by request hash, which makes a run replayable offline |
| `--eval-log FILE` | appends one JSON line per charged MPC evaluation |
| `--mpc-procs` | MPPI worker threads. **Speed only.** Results do not depend on the thread count |

Each iteration's local search may use the remaining budget divided by the remaining iterations, so
`--budget` and `--iterations` together set how much local search an iteration gets.

### 4.2 Output

While the run is going, `work/runs/<run-name>/best_live.json` is rewritten whenever the best design
improves, and with `--eval-log` every charged evaluation is appended to that file. At the end the run
directory holds:

| File | Contents |
|---|---|
| `result.json` | the final result: best design, config, per-iteration report, archive, token accounting |
| `iterations.json` | one record per iteration: hypothesis, action, candidate reward, local-search round scores, stall counter, `spent` |
| `trace.jsonl` | append-only event log of the whole run |
| `best_live.json` | the running best |

### 4.3 Determinism

* **The physics evaluator** is deterministic given `--no-noise --opt-seed 0`: the task is constructed
  with `force_std=0.0, torque_std=0.0` and every MPPI rollout draws from `mt19937(seed + sample_idx)`,
  which is independent of `--mpc-procs`. The same design always returns the same reward.
* **The language model** is pinned by `--llm-cache`. `design_agent.py` hashes the complete request
  body (model, messages, temperature, max_tokens, seed, any extra body fields) with SHA-256 and stores
  the completion under that hash. A rerun with the same seeds sends identical requests, so every call
  hits the cache. `--llm-seed` alone is not sufficient: vLLM's `seed` is not stable across server
  versions, batch compositions or hardware.
* In replay mode `result.json` reports cache hits instead of LLM calls and zero tokens.

---

## 5. The experience gate

The gate is a learned reward model that scores a candidate design **before** it is simulated, so the
agent can propose many and simulate only the promising few. Skipped designs are never simulated and
never charged against the budget.

Switch it on with `--gate on`. `--gate-preset` selects its settings:

| Preset | Over-generation | Threshold floor | Margin | Exploration bonus |
|---|---|---|---|---|
| `default` | 5 | 4.0 | 0.8 | 0.25 |
| `loose` | 6 | 4.0 | 1.5 | 0.5 |

The skip threshold is `max(floor, best-so-far − margin)`, so a small margin makes the gate stricter as
the run improves. The exploration bonus adds `bonus × ensemble_std` to the predicted reward.

### Retraining the gate (optional)

The trained model is shipped (`valuefn/valuefn_np.npz`, a 5-member ensemble exported to numpy so it
runs inside the container without PyTorch), together with its training set
(`valuefn/dataset.jsonl.gz`, rows of `(rule_sequence, terrain, reward, cheap structural features)`).
To retrain:

```bash
python3 valuefn/train_valuefn.py     # needs torch + scipy on the host; writes valuefn/valuefn.pt
python3 valuefn/export_npz.py        # torch -> numpy, writes valuefn_np.npz + tmeans.json
```

The training scripts read the gzipped dataset directly. `valuefn/aggregate.py` builds such a dataset
from the per-evaluation logs (`--eval-log`) of your own runs.

> **Vendored upstream scripts.** `RoboGrammar/` is included as it ships, so it also contains a few
> upstream analysis/plotting helpers (`examples/design_search/{plot,multiplot,results,viewer}.py`,
> `robots_diff_pool.py`) that import `matplotlib`, `pandas`, `seaborn`, `opencv`, `IPython` or
> `torch_geometric`. They are not needed to run DesignAgent, so those packages are not pinned in
> `requirements.txt`.

---

## 6. The terrains, and how they are mounted

DesignArena has 12 terrains. **Seven** are RoboGrammar's own and live in the container at
`/app/examples/design_search/tasks.py`: `FlatTerrainTask`, `RidgedTerrainTask`, `WallTerrainTask`,
`FrozenLakeTask`, `GapTerrainTask`, `SteppedTerrainTask`, `HillTerrainTask`. (That same file is
included here at `RoboGrammar/examples/design_search/tasks.py`, which is what the image is built
from.) Six of them appear in the RoboGrammar paper, and Hill is only in its released code.

**Five** are new and live in `terrains/db_terrains.py`: `BeamsTask` (a Bullet port of RoboMorph's
overhead-beam terrain), `LooseGravelTask`, `SlipperySlopeTask`, `NarrowBridgeTask`, `BoulderFieldTask`.
Each subclasses RoboGrammar's `ForwardSpeedTask` and only overrides `add_terrain(sim)`, so the robot,
the controller and the reward are untouched.

They are attached to the evaluator at import time, in
`llm_optimizer.load_robogrammar_dependencies()`:

```python
import tasks                      # RoboGrammar's own task module, from the container
...
sys.path.insert(0, <DESIGNBENCH_ROOT>/terrains)
import db_terrains
for name in ("BeamsTask", "LooseGravelTask", "SlipperySlopeTask",
             "NarrowBridgeTask", "BoulderFieldTask"):
    cls = getattr(db_terrains, name, None)
    if cls is not None and not hasattr(tasks, name):
        setattr(tasks, name, cls)      # additive: never shadows a RoboGrammar terrain
```

Everything downstream resolves a task with `getattr(tasks, task_name)`, so after this the new
terrains are indistinguishable from the built-in ones and `--task NarrowBridgeTask` just works. The
whole block is wrapped in `try/except`: if `db_terrains` fails to load, the seven original terrains
still work. `DESIGNBENCH_ROOT` is exported by `run.sh`; the mount is why `smoke_test.sh`
step 3 prints `TERRAINS_FOUND 12 / 12`.

`terrains/README.md` has the full table with each terrain's provenance, and
`terrains/render_terrain_gallery.py` renders the figure (needs an X display inside the container).

---

## 7. Other terrains, backbones and methods

**Other terrains.** Change `--task`, for example in a loop:

```bash
for T in RidgedTerrainTask WallTerrainTask GapTerrainTask BeamsTask BoulderFieldTask; do
  bash run.sh --task $T --model gemma-4-31b-it --llm-base-url http://localhost:8000/v1 \
    --no-noise --opt-seed 0 --output-root work/runs --run-name gemma4_${T}_s0
done
```

**Other open-weights backbones.** Serve the checkpoint with vLLM as in section 3.6 and pass its served
name to `--model`.

**API backbones.** Point `--llm-base-url` at any OpenAI-compatible endpoint and give the key in a
file, so it never appears on a command line:

```bash
LLM_API_KEY_FILE=$HOME/.my_key LLM_DROP_PARAMS=temperature \
  bash run.sh --task FlatTerrainTask --model <provider model id> --llm-base-url <https://.../v1> \
  --no-noise --opt-seed 0 --output-root work/runs --run-name api_flat_s0
```

`LLM_DROP_PARAMS` (comma separated, from `temperature,max_tokens,seed`) drops request fields the
provider rejects. The client also learns them automatically from a 400 response.

Two provider quirks the client already handles:

* *Reasoning models* that return `content: null` and put the answer in `reasoning_content` — handled
  transparently.
* *Thinking models* whose long chains blow the request timeout — export
  `LLM_EXTRA_BODY='{"chat_template_kwargs":{"enable_thinking":false}}'` and raise `LLM_TIMEOUT`
  (seconds, default 120). `LLM_EXTRA_BODY` is merged verbatim into the request body.

**Other methods.** `--mode robomorph-style` runs the RoboMorph-style re-prompting baseline with the
same grammar, evaluator and budget. `--gate on` adds the experience gate, and `--ablate refine` or
`--ablate recomb` removes a typed action.

**Seeds.** `--explore-seed` and `--llm-seed` are set together. Change both to get an independent run.

---

## 8. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `AttributeError: module 'argparse' has no attribute 'BooleanOptionalAction'` | the `.py38_polyfill` entry fell off `PYTHONPATH`; check `DESIGNBENCH_ROOT` points at this package |
| `ModuleNotFoundError: pyrobotdesign` | you are running on the host Python instead of inside the container, or the image build failed at the CMake stage |
| `TERRAINS_FOUND 7 / 12` in the smoke test | `terrains/db_terrains.py` was not found: `DESIGNBENCH_ROOT` is wrong, or the package is not bind-mounted |
| Smoke-test step 4 reward differs | the `pyrobotdesign` build differs (different Bullet/Eigen commit). Re-run `RoboGrammar/fetch_extern.sh` — it pins the exact commits — and rebuild |
| CMake fails on a Wayland pkg-config check | build the image from the provided `robogrammar.def`, which forces `-DGLFW_BUILD_WAYLAND=OFF -DGLFW_BUILD_X11=ON` |
| Image build aborts in `fontconfig` postinst | do not add `xorg-dev`; the definition file installs only the X11 dev libraries GLFW actually needs, for exactly this reason |
| `Model architecture ... is not supported` | vLLM is older than 0.24 |
| Agent makes 0 evaluations, log full of LLM timeouts | the model is slow; raise `LLM_TIMEOUT` and, for thinking models, disable thinking via `LLM_EXTRA_BODY` |
| Replay does not hit the cache | a request-body field differs. Check `--model`, `--temperature`, `--max-tokens`, `--llm-seed` and `LLM_DROP_PARAMS` against the original run |
| GPU memory still occupied after stopping vLLM | the server was `SIGKILL`ed; find and terminate the orphaned engine-core process group |

---

## 9. Licence and third-party code

See `LICENSE_AND_THIRD_PARTY.md`. In short: RoboGrammar is MIT-licensed (verified against
`RoboGrammar/LICENSE`), the vendored C++ helpers carry their own permissive licences, and the code
written for DesignAgent is released under MIT.
