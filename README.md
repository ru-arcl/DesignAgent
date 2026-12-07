<h1 align="center">DesignAgent</h1>
<p align="center"><b>Efficient and Adaptive Search Framework for Robot Morphology Design</b></p>
<p align="center">AAAI 2027</p>

<p align="center">
  <a href="https://ru-arcl.github.io/DesignAgent/"><img src="https://img.shields.io/badge/Project-Page-1e3a8a"></a>
  <img src="https://img.shields.io/badge/Paper-Coming%20Soon-6b7280">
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


This package contains the complete code needed to reproduce the paper's central results:
an LLM-driven agent (**DesignAgent**) that designs RoboGrammar robot morphologies, and the
12-terrain benchmark (**DesignArena**) it is evaluated on.

Everything is here except two things that cannot be shipped: the **model weights**
(tens of GB, downloaded from HuggingFace) and the **prebuilt container image**
(~650 MB, built from the definition file included here). Both are covered step by step below.

---

## 0. What you can reproduce, and what it costs

| | Reproduction | Needs | Wall clock | Result |
|---|---|---|---|---|
| **R1** | Verify the shipped artefacts | nothing (any Python 3) | seconds | all reported numbers, read back from the run artefacts |
| **R2** | Gemma-4-31B on Flat | container + 8 CPU cores. *No GPU in replay mode* | ~2–2.5 h | **reward 6.0742** |
| **R3** | Claude Opus 4.8 on Flat | container + 8 CPU cores. *No API key in replay mode* | ~3–3.5 h | **reward 6.1183** |
| **R4** | Experience-gate ablation (Fig. "Experience gate ablation on Flat") | container + 4–8 CPU cores | ~2 h per arm | gated **6.009** vs ungated **5.446** at 50 evaluations |

R2, R3 and R4 all have an **offline replay mode** (the default) that serves every language-model
response from a recorded cache shipped in `expected/`. In replay mode the runs need **no GPU, no
API key and no network** — only the CPU physics evaluator actually runs, and the result is
bit-for-bit identical to the shipped artefacts. Running against a live model instead is also
documented; because sampling temperature is 0.5 it will produce a slightly different trajectory.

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
├── run_design_agent.sh           runs design_agent.py inside the container (argument passthrough)
├── singularity_python.sh         runs any python command inside the container (used by smoke_test.sh)
├── run_agentx_llm.sh             driver: serve an open-weights model with vLLM, sweep terrains
├── run_agentx_api.sh             driver: same, but against a remote OpenAI-compatible API
├── reproduce_gemma4_flat.sh      R2, one command
├── reproduce_opus_flat.sh        R3, one command
├── run_gate_ablation.sh          R4, one command
├── smoke_test.sh                 4-step environment check, run this first
│
├── .py38_polyfill/               argparse backport so the agent runs on the container's Python 3.8
│   └── sitecustomize.py
│
├── terrains/                     the 5 new DesignArena terrains
│   ├── db_terrains.py            BeamsTask, LooseGravelTask, SlipperySlopeTask, BalanceBeamTask, BoulderFieldTask
│   ├── render_terrain_gallery.py renders the 12-terrain figure
│   └── README.md                 the 12-terrain table (7 from RoboGrammar + 5 new)
│
├── RoboGrammar/                  the physics/grammar backend (MIT, upstream, lightly extended)
│   ├── robogrammar.def           Singularity/Apptainer definition -> builds the evaluator image
│   ├── Dockerfile                upstream Docker path (use --build-arg BENCHMARK=true)
│   ├── fetch_extern.sh           clones the 7 third-party submodules at pinned commits
│   ├── CMakeLists.txt, core/, examples/{design_search,python_bindings,rule_viewer}/, data/
│   ├── eval_rule_seq.py          standalone "rule sequence -> reward" helper
│   └── LICENSE                   MIT
│
├── valuefn/                      the learned experience gate used in R4
│   ├── vf_gate.py, vf_features.py     numpy-only inference (runs inside the container)
│   ├── valuefn_np.npz, tmeans.json    the trained 5-model ensemble, exported to numpy
│   ├── good_recipe.json               optional structural prior
│   ├── dataset.jsonl.gz               40,489 (rule sequence, terrain, reward) training rows
│   └── aggregate.py, train_valuefn*.py, export_npz.py, good_design_analysis.py
│
└── expected/                     ground truth for every reproduction
    ├── verify.py                 compare your run against the shipped result
    ├── champion_budget_check.py  at which evaluation was the champion first found?
    ├── gate_ab_curve.py          best-so-far vs charged evaluations, for R4
    ├── gemma4_flat/              R2: result.json, iterations.json, trace.jsonl, best_live.json,
    │                                 mpc_evals.jsonl, run.log, llm_cache/ (25 responses)
    ├── opus_flat/                R3: same, llm_cache/ has 40 responses
    └── gate_ablation/
        ├── gated/                R4 gated arm (full artefacts + 33 cached responses)
        └── ungated/              R4 ungated arm (see the caveat in section 9)
```

---

## 2. Prerequisites

### 2.1 Hardware

| | Minimum | What we used |
|---|---|---|
| CPU | 8 cores free for the MPC evaluator | 64-core machine, `--mpc-procs 8` |
| RAM | 16 GB (container build peaks higher) | 512 GB |
| GPU | **only for a live language model.** One card with ≥ 64 GB to hold `gemma-4-31b-it` in bf16. Not needed at all in replay mode | 1× NVIDIA RTX PRO 6000 Blackwell (96 GB) |
| Disk | ~20 GB for the container build, plus the model weights (~62 GB for a 31B bf16 checkpoint) | |

The language model and the physics evaluator are completely decoupled: the agent talks to the
model over HTTP. You can serve the model on one machine and run the agent on another.

### 2.2 Software — reference environment

Everything below was measured on the machine that produced the reported numbers.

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

* **The agent runs INSIDE the container**, not on the host. `run_design_agent.sh` bind-mounts this
  package into the container and executes `design_agent.py` there. That is the only way to import
  the compiled `pyrobotdesign` bindings.
* The agent code targets Python 3.8 (it uses `from __future__ import annotations` throughout). Its
  single Python 3.9+ dependency, `argparse.BooleanOptionalAction`, is back-ported by
  `.py38_polyfill/sitecustomize.py`, which is injected via `PYTHONPATH` — this is why
  `run_design_agent.sh` sets `PYTHONPATH=$ROOT/.py38_polyfill:...`. If you see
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
(section 3.3). `run_design_agent.sh` supports `CONTAINER_RUNTIME=docker`.
Note: we had no Docker on our host, so the Docker path is provided as a convenience and was
**not** exercised end-to-end by us; the Singularity path is the one all reported numbers came from.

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
Build it once; every reproduction reuses it.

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

`run_design_agent.sh` mounts **this package directory** into the container at the same absolute path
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
≥ 64 GB (we used a 96 GB card at `--gpu-memory-utilization 0.85`). No quantisation was used for any
reported number.

Serve it exactly as we did:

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
> vLLM leaves an orphaned engine-core subprocess holding GPU memory. `run_agentx_llm.sh` does this
> for you.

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
4. one deterministic MPC evaluation of the reported champion design

   ```
   [0,1,2,3,4,5,16,18,1,2,4,5,16,18,11,10,10,9,8,7,13,9,8,6]  on FlatTerrainTask
   --no-noise --opt-seed 0   ->   reward 6.074227490946647
   ```

   and compares it to the shipped value. This is the single strongest check that your build is
   correct: it exercises the grammar, the graph construction, the Bullet simulation and the MPPI
   controller, and the expected answer is exact.

If step 4 disagrees, do not start a reproduction — a different `pyrobotdesign` build will shift every
number.

---

## 4. R1 — verify the shipped artefacts (no GPU, no container, seconds)

```bash
python3 expected/verify.py --expected expected/gemma4_flat
python3 expected/verify.py --expected expected/opus_flat
python3 expected/champion_budget_check.py
python3 expected/gate_ab_curve.py
```

This reads back every number the paper reports directly from the run artefacts. Use it to confirm
that the claims and the shipped data agree before you spend hours reproducing them.

---

## 5. R2 — Gemma-4-31B on Flat: reward 6.0742

### 5.1 One command

```bash
cd <this package>
bash reproduce_gemma4_flat.sh            # offline replay, no GPU needed
```

or, against a live model (start the vLLM server from section 3.6 first):

```bash
REPLAY=0 PORT=8000 bash reproduce_gemma4_flat.sh
```

### 5.2 The exact command underneath

`reproduce_gemma4_flat.sh` is a thin wrapper around exactly this — the invocation that produced the
reported number:

```bash
bash run_design_agent.sh \
  --task FlatTerrainTask --mode agentx \
  --model gemma-4-31b-it --llm-base-url http://localhost:8000/v1 \
  --temperature 0.5 --max-tokens 8192 \
  --no-noise --opt-seed 0 --mpc-procs 8 \
  --max-rule-seq-len 100 --budget 500 --iterations 25 --ls-rounds 5 --neighbors 6 \
  --output-root work/runs --run-name agentx_gemma4_b500_s0 \
  --explore-seed 0 --llm-seed 0 --llm-cache work/cache_agentx_gemma4_b500_s0
```

| Flag | Meaning |
|---|---|
| `--mode agentx` | the DesignAgent loop: per iteration, one LLM call produces a hypothesis + a typed action, the action is evaluated, then a budgeted local search deepens the current best |
| `--budget 500` | **cap** on charged MPC evaluations. The run does not reach it (see 5.4) |
| `--iterations 100` | number of hypothesis → test → refine iterations. This, not the budget, is what ends the run |
| `--ls-rounds 5` | at most 5 hill-climbing rounds per iteration; a round that fails to improve stops the local search early |
| `--neighbors 6` | neighbours generated per local-search round |
| `--max-rule-seq-len 25` | grammar derivations are capped at 25 rule applications |
| `--no-noise --opt-seed 0` | the physics evaluator is made deterministic: actuator force/torque noise is switched off and the MPPI sampler is seeded |
| `--explore-seed 0` | seeds the agent's mutation/recombination RNG |
| `--llm-seed 0` | sent to the sampler as `seed`, and part of the LLM cache key |
| `--llm-cache DIR` | memoise completions by request hash — this is what makes replay exact |
| `--mpc-procs 8` | MPPI worker threads. **Speed only.** Each rollout is seeded per sample index (`std::mt19937 generator(sample_seed + sample_idx)` in `RoboGrammar/core/src/optim.cpp`), so results do not depend on the thread count |

**This is a budget-500 run.** The 500-evaluation Gemma-4 cell in the paper is a different, smaller
run that reaches 5.687; do not confuse the two. What makes 6.0742 legitimate at the paper's
500-evaluation budget is that the champion was already found at evaluation ≤ 283 —
`expected/champion_budget_check.py` verifies this from the agent's own counter.

### 5.3 What to expect while it runs

* Wall clock: **2 h 27 min** for the original run (411 evaluations, `--mpc-procs 8`, on a busy
  64-core machine). Replay mode is slightly faster because there is no LLM latency.
* One line per iteration on stdout, plus `work/runs/agentx_gemma4_b500_s0/best_live.json` updated
  whenever the best improves — safe to `watch` it.
* Every charged evaluation is appended to `work/vf_agentx_gemma4_b500_s0.jsonl`, one JSON object per
  line (`rule_sequence`, `reward`, structural features). Its line count is the charged evaluation
  count.

### 5.4 Why 411 evaluations and not 500

The agent runs a **fixed 25 iterations**. Each iteration is allotted an equal share of the *remaining*
budget (`(budget - spent) / remaining_iterations`, i.e. 80 evaluations for the first iteration), but
the local search inside an iteration **stops as soon as a hill-climbing round fails to improve on the
previous one** (`deep_local_search` in `design_agent.py`). In practice each iteration converges after
2–5 rounds and spends 12–25 evaluations, so 25 iterations consume 411 of the 500 allowed. The budget
is a ceiling, not a target: the run ends because the iteration schedule is exhausted, having converged
early inside each iteration.

### 5.5 Expected result

```
best reward        6.074227490946647
best rule_sequence [0, 1, 2, 3, 4, 5, 16, 18, 1, 2, 4, 5, 16, 18, 11, 10, 10, 9, 8, 7, 13, 9, 8, 6]
evaluations_spent  411
steps              25
LLM                25 calls, 34,457 tokens (original run; a replay reports 25 cache hits and 0 tokens)
archive            8 designs
```

Written to `work/runs/agentx_gemma4_b500_s0/`:

| File | Contents |
|---|---|
| `result.json` | the final result: best design, config, per-iteration report, archive, token accounting |
| `iterations.json` | one record per iteration: hypothesis, action, candidate reward, local-search round scores, stall counter, `spent` |
| `trace.jsonl` | append-only event log of the whole run |
| `best_live.json` | the running best, rewritten on every improvement |

### 5.6 Verify

`reproduce_gemma4_flat.sh` runs this for you at the end; you can also run it by hand:

```bash
python3 expected/verify.py --expected expected/gemma4_flat \
                           --run work/runs/agentx_gemma4_b500_s0
python3 expected/champion_budget_check.py --run work/runs/agentx_gemma4_b500_s0
```

`verify.py` exits 0 on an exact match and prints a per-field diff otherwise.

### 5.7 Determinism

Two independent sources of randomness are pinned.

* **The physics evaluator** is deterministic given `--no-noise --opt-seed 0`: the task is constructed
  with `force_std=0.0, torque_std=0.0` and every MPPI rollout draws from `mt19937(seed + sample_idx)`,
  which is independent of `--mpc-procs`. The same design always returns the same reward, to the last
  bit — which is why `smoke_test.sh` can compare against an exact float.
* **The language model** is pinned by `--llm-cache`. `design_agent.py` hashes the complete request
  body (model, messages, temperature, max_tokens, seed, any extra body fields) with SHA-256 and stores
  the completion under that hash. On a re-run with the same seeds the request bodies are identical, so
  every call hits the cache and the exact trajectory is replayed offline, with no network access.

  Without the cache, a fresh vLLM at temperature 0.5 samples differently and you will get a nearby but
  not identical trajectory. `--llm-seed` alone is not sufficient: vLLM's `seed` gives per-request
  determinism, but not across different server versions, batch compositions or hardware.

  A consequence worth knowing: in replay mode `result.json` reports `"calls": 0, "cache_hits": 25` and
  zero tokens, while the shipped reference reports `"calls": 25, "cache_hits": 0`. `verify.py`
  deliberately ignores the token fields for this reason.

---

## 6. R3 — Claude Opus 4.8 on Flat: reward 6.1183

This is the paper's best Flat cell. It was produced with a **paid API model**, not a locally served
one, so the honest situation is:

* **the documented path is offline replay** — the 40 recorded completions are shipped in
  `expected/opus_flat/llm_cache/`, and replaying them needs no API key, no network and no GPU;
* running it fresh against the live API costs real money and, at temperature 0.5, will not follow the
  identical trajectory.

```bash
bash reproduce_opus_flat.sh                                   # replay (default)

LLM_API_KEY_FILE=$HOME/.llm_api_key \
REPLAY=0 bash reproduce_opus_flat.sh                          # live API
```

The underlying command:

```bash
bash run_design_agent.sh \
  --task FlatTerrainTask --mode agentx \
  --model claude-opus-4-8 --llm-base-url https://api.anthropic.com/v1 \
  --temperature 0.5 --max-tokens 8192 \
  --no-noise --opt-seed 0 --mpc-procs 8 \
  --max-rule-seq-len 100 --budget 500 --iterations 40 --ls-rounds 5 --neighbors 6 \
  --output-root work/runs --run-name agentx_opus_b500_s2 \
  --explore-seed 2 --llm-seed 2 --llm-cache work/cache_agentx_opus_b500_s2
```

with `LLM_DROP_PARAMS=temperature` exported into the container. Claude Opus 4.8 deprecates the
`temperature` request field, so the paper's run omitted it; since the LLM cache key is a hash of the
**full request body**, this must be set or the cached responses will not be found.
`reproduce_opus_flat.sh` sets it for you.

**Expected result**

```
best reward        6.118285643424732
best rule_sequence [0, 1, 2, 3, 4, 12, 16, 1, 6, 18, 12, 7, 12, 5, 8, 8, 2, 18, 8, 5]
evaluations_spent  734
steps              40
LLM                40 calls, 68,288 tokens
wall clock         3 h 21 min for the original run
```

**Budget honesty.** This run was launched with `--budget 500` and spent 734 evaluations, but the
champion was already reached inside the paper's 500-evaluation budget:

```bash
python3 expected/champion_budget_check.py --run expected/opus_flat
# opus_flat   best 6.1183   champion first reached at spent <= 394 ...  WITHIN the 500-evaluation budget
```

The script reads the agent's own `spent` counter out of `iterations.json` and finds the first
iteration whose `best_after` equals the final best. Because `spent` is written at the *end* of an
iteration, 394 is an upper bound — the champion actually appeared in local-search round 4 of 5 of
iteration 21, so somewhat earlier. Either way it is comfortably below 500.

---

## 7. R4 — the experience-gate ablation

The gate is a learned reward model that scores a candidate design **before** it is simulated, so the
agent can propose many and simulate only the promising few. Skipped designs are never simulated and
never charged against the budget.

**How it is switched on: environment variables, not a CLI flag.** There is no `--value-gate` option.
`design_agent.py` reads:

| Variable | Value in the ablation | Meaning |
|---|---|---|
| `VALUE_GATE` | `1` | load `valuefn/valuefn_np.npz` and screen proposals |
| `VALUE_GATE_MODE` | `threshold` | skip anything predicted below tau (alternative: `topn`, keep a fixed fraction) |
| `VALUE_GATE_OVER` | `5` | over-generate 5× as many proposals as will be simulated |
| `VALUE_GATE_TAU` | `4.0` | absolute floor for the threshold |
| `VALUE_GATE_MARGIN` | `0.8` | adaptive part: tau = best-so-far − margin |
| `VALUE_GATE_EXPLORE` | `0.25` | add `explore × ensemble_std` to the predicted mean (UCB-like) |

Inside the container these are passed as `SINGULARITYENV_*` / `APPTAINERENV_*`; `run_gate_ablation.sh`
handles that.

### Provenance of these values — please read before changing them

`OVER=5, TAU=4.0, MARGIN=0.8, EXPLORE=0.25` is the **exact** configuration that produced the reported
gate-ablation figure. `run_gate_ablation.sh` ships it as its default (`GATE_PRESET=paper`) and it must
be kept to reproduce the paper's numbers.

`MARGIN=0.8` is **deliberately conservative**, and this visibly shapes the curve. The skip threshold is
adaptive, `tau = best_so_far − margin`, so a tight margin makes tau climb quickly as the run improves.
Once the gated arm reaches 6.009 at evaluation 40, tau sits near 5.2 and the gate begins skipping
candidates whose *true* reward is above ~5.5 — those designs are never simulated, so they can never
become the new best. That is why the gated curve is **flat from evaluation 40 all the way to 156
without a single further improvement**. A user looking at that plateau should read it as the
threshold doing its job, not as a bug or a stalled run.

Later experiments in this project used a **looser** configuration —
`OVER=6, TAU=4.0, MARGIN=1.5, EXPLORE=0.5` — which admits more borderline candidates and keeps
improving for longer. It is available here for anyone who wants to explore the gate's behaviour:

```bash
GATE_PRESET=loose bash run_gate_ablation.sh
```

but **its results are not the ones reported in the paper**. The script prints a warning, writes those
runs with a `_loose` suffix so they cannot be confused with the paper's runs, and forces `REPLAY=0`
(the shipped LLM caches do not apply to a different search trajectory).

**Run it:**

```bash
bash run_gate_ablation.sh                       # replay both arms from the shipped caches
REPLAY=0 PORT=8000 bash run_gate_ablation.sh    # against a live gemma-4-31b-it
```

Both arms are identical — `gemma-4-31b-it`, `FlatTerrainTask`, `--budget 350`, all three seeds 0,
temperature 0.5, `--iterations 40 --ls-rounds 5 --neighbors 6`, `--max-tokens 4096` — except for the
gate. The script runs them sequentially by default (`PARALLEL=1` to run both at once, as the original
experiment did, at the cost of twice the CPU).

> **Replay coverage, and the state of the ungated arm.** The gated arm's cache is complete: 33
> recorded responses for its 33 LLM calls, so it replays end to end.
>
> The ungated arm is different, and we state it plainly: **it was terminated by the job scheduler
> rather than run to completion.** Its shipped LLM cache holds **18 calls**, which cover **all 152
> charged MPC evaluations** the arm actually completed (of its 350-evaluation budget). Both
> comparison points used in the paper lie **inside** that cached region: the arm's best of **5.4461 is
> first reached at evaluation 48 and never changes afterwards**, over the remaining 104 evaluations.
> So the 30- and 50-evaluation comparison replays faithfully, but the ungated replay will not run to a
> clean finish offline — after the 18th LLM call there is nothing left to serve. Point it at a live
> `gemma-4-31b-it` (`REPLAY=0`) if you want the full arm.

**Verified numbers** (`python3 expected/gate_ab_curve.py`):

| charged MPC evaluations | gated | ungated | gain |
|---|---|---|---|
| 30 | 5.5060 | 5.1631 | +0.3429 |
| 50 | **6.0090** | **5.4461** | **+0.5629** |
| final (≈155) | 6.0090 | 5.4461 | |

The gated arm screened 2,182 candidate designs and skipped 2,040 of them without simulation,
finishing with 156 charged evaluations; the ungated arm made 152.

**The 500-evaluation reference point is a different run.** Neither A/B arm reaches 500 evaluations —
they stop at ~155 of their 350 budget. The 6.074 reference is the separate full-budget **ungated**
run `agentx_gemma4_b500_s0`, i.e. exactly the run reproduced in section 5. So the figure combines
two things and the README states it plainly:

* the 30- and 50-evaluation points come from the matched A/B pair;
* the 500-evaluation point comes from the full-budget ungated run.

They are not one curve from one run. The claim this supports is: **at 50 evaluations the gated run
reaches 6.009 against the ungated run's 5.446 (+0.563), which is 98.9 % of the 6.074 that the ungated
run needs roughly ten times the budget to reach.**

### Retraining the gate (optional)

The trained model is shipped (`valuefn/valuefn_np.npz`, a 5-member ensemble exported to numpy so it
runs inside the container without PyTorch), together with the full training set
(`valuefn/dataset.jsonl.gz`, 40,489 rows of `(rule_sequence, terrain, reward, cheap structural
features)` harvested from real MPC evaluations). To retrain:

```bash
gunzip -k valuefn/dataset.jsonl.gz
python3 valuefn/train_valuefn.py     # needs torch + scipy on the host; writes valuefn/valuefn.pt
python3 valuefn/export_npz.py        # torch -> numpy, writes valuefn_np.npz + tmeans.json
```

> **Vendored upstream scripts.** `RoboGrammar/` is included as it ships, so it also contains a few
> upstream analysis/plotting helpers (`examples/design_search/{plot,multiplot,results,viewer}.py`,
> `robots_diff_pool.py`) that import `matplotlib`, `pandas`, `seaborn`, `opencv`, `IPython` or
> `torch_geometric`. **None of them is on any reproduction path in this README**, so those packages are
> deliberately *not* pinned in `requirements.txt`; install them yourself only if you want to run those
> upstream tools.

> **Value-model dataset.** It ships gzipped as `valuefn/dataset.jsonl.gz` (15 MB raw, 1.3 MB packed).
> `aggregate.py`, `train_valuefn.py`, `train_valuefn_balanced.py` and `good_design_analysis.py` accept
> either the plain or the gzipped file, so no manual decompression is needed.

`valuefn/aggregate.py` is the script that built `dataset.jsonl` from the per-evaluation logs of all
our runs. Only the three runs relevant to this package's reproductions are shipped, so re-running
`aggregate.py` here will produce a much smaller dataset — it is included for transparency about how
the training set was assembled, not as a step of the reproduction.

---

## 8. The terrains, and how they are mounted

DesignArena has 12 terrains. **Seven** are RoboGrammar's own and live in the container at
`/app/examples/design_search/tasks.py`: `FlatTerrainTask`, `RidgedTerrainTask`, `WallTerrainTask`,
`FrozenLakeTask`, `GapTerrainTask`, `SteppedTerrainTask`, `HillTerrainTask`. (That same file is
included here at `RoboGrammar/examples/design_search/tasks.py`, which is what the image is built
from.)

**Five** are new and live in `terrains/db_terrains.py`: `BeamsTask` (a Bullet port of RoboMorph's
overhead-beam terrain), `LooseGravelTask`, `SlipperySlopeTask`, `BalanceBeamTask`, `BoulderFieldTask`.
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
             "BalanceBeamTask", "BoulderFieldTask"):
    cls = getattr(db_terrains, name, None)
    if cls is not None and not hasattr(tasks, name):
        setattr(tasks, name, cls)      # additive: never shadows a RoboGrammar terrain
```

Everything downstream resolves a task with `getattr(tasks, task_name)`, so after this the new
terrains are indistinguishable from the built-in ones and `--task BalanceBeamTask` just works. The
whole block is wrapped in `try/except`: if `db_terrains` fails to load, the seven original terrains
still work. `DESIGNBENCH_ROOT` is exported by `run_design_agent.sh`; the mount is why `smoke_test.sh`
step 3 prints `TERRAINS_FOUND 12 / 12`.

`terrains/README.md` has the full table with each terrain's provenance, and
`terrains/render_terrain_gallery.py` renders the figure (needs an X display inside the container).

---

## 9. Honest notes on the shipped artefacts

* **`expected/gate_ablation/ungated/` has no `result.json`.** The ungated arm of the A/B was
  **terminated by the job scheduler**, not run to completion: it stopped at 152 of its 350 charged
  evaluations, before the agent could write its final result. What exists — `best_live.json`,
  `trace.jsonl`, `mpc_evals.jsonl` (152 lines) and an LLM cache of **18 calls covering all 152 charged
  evaluations** — is shipped unmodified; nothing was reconstructed. The two comparison points used in
  the paper (30 and 50 evaluations) lie **inside the cached region**, and the arm's best of **5.4461 is
  first reached at evaluation 48 and never changes afterwards** over the remaining 104 evaluations, so
  the early termination does not affect the reported comparison. See also the replay-coverage note in
  section 7.
* **The gated arm's plateau after evaluation 40 is the threshold, not a bug.** `VALUE_GATE_MARGIN=0.8`
  is the conservative value behind the reported figure; it makes the adaptive threshold climb fast
  enough to start skipping candidates above ~5.5 true reward once the arm reaches 6.009. Section 7
  explains this in full and documents the looser configuration used by later experiments.
* **The 500-evaluation point of the gate figure is a different run** from the A/B pair — see section 7.
* **R2 is a budget-500 run**, not the paper's 500-budget Gemma-4 cell (which reaches 5.687). The
  reported 6.0742 is legitimate at a 500-evaluation budget because the champion was found at
  evaluation ≤ 283.
* **`--mpc-procs` does not change results**, only speed; the MPPI sampler is seeded per sample index.
* **The Docker path is untested by us** (our host has no Docker). All reported numbers come from the
  Singularity path.

---

## 10. Running the other terrains and the other backbones

**Other terrains, same backbone.** `--task` takes any of the 12 class names:

```bash
MODEL_PATH=./models/gemma-4-31b-it MODEL_NAME=gemma-4-31b-it \
TERRAINS="RidgedTerrainTask WallTerrainTask FrozenLakeTask GapTerrainTask \
          SteppedTerrainTask HillTerrainTask BeamsTask LooseGravelTask \
          SlipperySlopeTask BalanceBeamTask BoulderFieldTask" \
SEED=0 bash run_agentx_llm.sh
```

`run_agentx_llm.sh` serves the model once, then runs the terrains one after another, and skips any
whose `result.json` already exists, so it is safely resumable. Every run costs roughly what R2 costs.

**Other open-weights backbones.** Only `MODEL_PATH` / `MODEL_NAME` change:

```bash
MODEL_PATH=./models/<checkpoint> MODEL_NAME=<served name> TERRAINS=FlatTerrainTask \
  bash run_agentx_llm.sh
```

Two provider quirks the client already handles:

* *Reasoning models* that return `content: null` and put the answer in `reasoning_content` — handled
  transparently.
* *Thinking models* whose long chains blow the request timeout — export
  `LLM_EXTRA_BODY='{"chat_template_kwargs":{"enable_thinking":false}}'` and raise `LLM_TIMEOUT`
  (seconds, default 120). `LLM_EXTRA_BODY` is merged verbatim into the request body.

**Other API backbones.** Use `run_agentx_api.sh` with any OpenAI-compatible endpoint:

```bash
MODEL=<provider model id> TAG=<short name> URL=<https://.../v1> \
LLM_API_KEY_FILE=$HOME/.my_key TASK=FlatTerrainTask SEEDS=0 \
DROP_PARAMS=temperature bash run_agentx_api.sh
```

`DROP_PARAMS` (comma separated, from `temperature,max_tokens,seed`) drops or renames request fields
the provider rejects; the client also learns them automatically from a 400 response. The key is read
from a file and forwarded through the container runtime's environment passthrough, so it never
appears on a command line.

**Seeds.** Every reported cell is a single seed, stated explicitly (`--explore-seed` = `--llm-seed`).
Change both together to get an independent run.

---

## 11. Troubleshooting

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
| Replay does not hit the cache | a request-body field differs. Check `--model`, `--temperature`, `--max-tokens`, `--llm-seed` and `LLM_DROP_PARAMS` against the reproduction script |
| GPU memory still occupied after stopping vLLM | the server was `SIGKILL`ed; find and terminate the orphaned engine-core process group |

---

## 12. Licence and third-party code

See `LICENSE_AND_THIRD_PARTY.md`. In short: RoboGrammar is MIT-licensed (verified against
`RoboGrammar/LICENSE`), the vendored C++ helpers carry their own permissive licences, and the code
written for this paper is released under MIT.
