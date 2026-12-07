# Licence and third-party code

## Code written for this paper

The following files were written by the DesignAgent authors and are released under the
**MIT licence** (text below):

```
design_agent.py            llm_optimizer.py
run_design_agent.sh        run_agentx_llm.sh          run_agentx_api.sh
reproduce_gemma4_flat.sh   reproduce_opus_flat.sh     run_gate_ablation.sh
smoke_test.sh              singularity_python.sh
.py38_polyfill/sitecustomize.py
terrains/db_terrains.py    terrains/render_terrain_gallery.py    terrains/README.md
valuefn/*.py               valuefn/*.npz  valuefn/*.json  valuefn/dataset.jsonl.gz
expected/verify.py         expected/champion_budget_check.py     expected/gate_ab_curve.py
RoboGrammar/robogrammar.def   RoboGrammar/fetch_extern.sh   RoboGrammar/eval_rule_seq.py
README.md                  requirements.txt
```


```
MIT License

Copyright (c) 2026 The DesignAgent Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Third-party code included in this package

### RoboGrammar — `RoboGrammar/`

The physics/grammar backend (robot grammar, Bullet-based simulator, MPPI controller, the
`pyrobotdesign` Python bindings, and the seven original terrains in
`examples/design_search/tasks.py`).

* **Licence: MIT.** Verified by reading `RoboGrammar/LICENSE` in this package: it is the standard MIT
  text, "Copyright (c) 2020" followed by the eight upstream authors.
* Redistribution is therefore permitted, provided the copyright and permission notice is retained —
  `RoboGrammar/LICENSE` is included unmodified.
* **Modifications by us:** `robogrammar.def` (a new Singularity/Apptainer definition translated from
  the upstream `Dockerfile`), `fetch_extern.sh` (new), `eval_rule_seq.py` (new). The upstream C++
  core, `examples/design_search/`, `examples/python_bindings/`, `examples/rule_viewer/`,
  `CMakeLists.txt`, `data/` and the requirements files are unmodified.
* **Removed from this copy** (not needed to build or run the evaluator, and omitted to keep the
  package small): `examples/graph_learning/`, `examples/rl/`, `examples/prompts/`,
  `examples/xml_parser/`, `examples/server.py`, `media/`. Restore them from the upstream repository
  if you need them.

### Vendored C++ helpers — `RoboGrammar/extern/`

Two small dependencies that upstream vendors as files rather than submodules are included, each with
its own licence file:

| Directory | Project | Licence |
|---|---|---|
| `extern/args` | `args.hxx` command-line parser | MIT (see `extern/args/LICENSE`) |
| `extern/ThreadPool` | header-only thread pool | zlib-style permissive (see `extern/ThreadPool/COPYING`) |

### Third-party dependencies NOT included

The seven libraries below are ordinary git submodules of upstream RoboGrammar. They add roughly
240 MB of unmodified third-party source, so they are **not** redistributed here.
`RoboGrammar/fetch_extern.sh` clones each at the exact commit our container was built from.

| Library | Licence | Pinned commit |
|---|---|---|
| bullet3 | zlib | `63c4d67e337017f9d8b298c900e9aabdb69296e7` |
| glfw | zlib/libpng | `dbadda26835ec5089ef922e6c290bcf58cf12056` |
| eigen | MPL2 | `36b95962756c1fce8e29b1f8bc45967f30773c00` |
| PEGTL | MIT (Boost-style) | `54a2e32bf4593ed86782b4882702286cc8d621f9` |
| lodepng | zlib | `c572511174ce6864574acda70cb0cbe9ec39e23b` |
| tinyxml2 | zlib | `3324d04d58de9d5db09327db6442f075e519f11b` |
| pybind11 | BSD-3-Clause | `d36f5dd5a4ee012e7969617ff67c4fd816bdc927` |

Their licences apply as published by their upstream projects; consult each repository after cloning.

### Runtime dependencies not included

* **Model weights** (`gemma-4-31b-it` and any other backbone) are downloaded from HuggingFace under
  their own model licences, which you must accept there. No weights are redistributed here.
* **vLLM** (Apache-2.0) and its dependency tree are installed with pip from `requirements.txt`.
* **Ubuntu 20.04 base image and its apt packages**, pulled during the container build under their
  respective licences.

### Data

`valuefn/dataset.jsonl.gz` (40,489 rows) and everything under `expected/` were generated by us by
running the code in this package. They contain only rule sequences, rewards, structural features,
and language-model completions produced during those runs.
