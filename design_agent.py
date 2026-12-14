#!/usr/bin/env python3
"""Tool-based ReAct DesignAgent for RoboGrammar morphology search.

Unlike llm_optimizer.py's fixed propose->repair->evaluate->feedback pipeline, this
is an agentic loop: the LLM autonomously CHOOSES which tool to call each step
(inspect the grammar, validate a sketch cheaply, repair an illegal sequence,
spend budget on a costly MPC evaluation, or review the best designs so far),
reasoning over observations until an evaluation budget is exhausted. It converges
by keeping an elite archive that is surfaced back to the model via get_best().

Reuses the proven building blocks from llm_optimizer.py:
  - build_rule_search_context / analyze_rule_sequence_with_context  (validate)
  - locally_repair_and_complete_rule_sequence                       (repair)
  - evaluate_rule_sequence_locally                                  (evaluate, MPC)
  - merge_elite_archive / make_elite_archive_entry                  (convergence)

Runs INSIDE robogrammar.sif (py3.8 + polyfill + pyrobotdesign), driven by the
local Qwen vLLM server. See run_design_agent.sh.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_optimizer as L  # reuse its building blocks


# --------------------------------------------------------------------------- LLM
class LLMClient:
    """Minimal OpenAI-compatible chat client (urllib, retries, JSON extraction)."""

    def __init__(self, base_url: str, model: str, api_key: str = "dummy",
                 temperature: float = 0.5, max_tokens: int = 700, timeout: int = 120,
                 seed: Optional[int] = None, cache_dir: Optional[str] = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        # LLM_TIMEOUT env overrides the per-call socket timeout. Slow reasoning models (e.g. Qwen3.5/3.6,
        # a MoE+mamba thinking model at ~18 tok/s) need far more than the 120s default or every call times
        # out after the emitting all the reasoning tokens -> "LLM call failed after 4 retries: timed out".
        self.timeout = int(os.environ.get("LLM_TIMEOUT", timeout))
        # LLM_EXTRA_BODY (JSON) is merged verbatim into every request body -> lets a run pass provider-
        # specific fields without a code change, e.g. disable Qwen3 thinking to keep calls short + fast:
        #   LLM_EXTRA_BODY='{"chat_template_kwargs":{"enable_thinking":false}}'
        self.extra_body = {}
        _eb = os.environ.get("LLM_EXTRA_BODY", "").strip()
        if _eb:
            try:
                self.extra_body = json.loads(_eb)
            except Exception:
                self.extra_body = {}
        self.seed = seed                       # sent to the sampler (vLLM) for reproducible proposals
        self.cache_dir = cache_dir             # memoize completions by prompt-hash -> bit-exact replay
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.n_calls = 0
        self.cache_hits = 0
        self.cache_misses = 0
        # Gemma chat templates reject a separate "system" role -> fold system into the first user turn.
        self.merge_system = "gemma" in model.lower()
        # some paid models reject/deprecate params (e.g. Opus 4.8 deprecates `temperature`; some OpenAI
        # models want `max_completion_tokens` instead of `max_tokens`). Drop/rename them -- env-seeded via
        # LLM_DROP_PARAMS and auto-learned on a 400 -- so ONE OpenAI-compatible client works across local
        # vLLM AND every API provider (Anthropic / OpenAI / xAI / Google).
        self.drop_params = set(p.strip() for p in os.environ.get("LLM_DROP_PARAMS", "").split(",") if p.strip())

    def _build_body(self, messages):
        b = {"model": self.model, "messages": messages}
        if "temperature" not in self.drop_params:
            b["temperature"] = self.temperature
        if "max_tokens" in self.drop_params:
            b["max_completion_tokens"] = self.max_tokens   # renamed by some models
        else:
            b["max_tokens"] = self.max_tokens
        if self.seed is not None and "seed" not in self.drop_params:
            b["seed"] = self.seed
        if self.extra_body:
            b.update(self.extra_body)   # e.g. chat_template_kwargs to disable Qwen3 thinking
        return b

    def chat(self, messages: List[Dict[str, str]], retries: int = 4) -> str:
        if self.merge_system and messages and messages[0].get("role") == "system":
            sys_txt = messages[0].get("content", "")
            rest, merged, injected = messages[1:], [], False
            for m in rest:
                if not injected and m.get("role") == "user":
                    merged.append({"role": "user", "content": f"{sys_txt}\n\n{m.get('content','')}"})
                    injected = True
                else:
                    merged.append(m)
            if not injected:
                merged.insert(0, {"role": "user", "content": sys_txt})
            messages = merged
        body_obj = self._build_body(messages)
        # response cache: identical request (model+messages+temp+max_tokens+seed) -> identical reply,
        # so a re-run with the same seeds replays the EXACT search trajectory offline (0 network calls).
        cpath = None
        if self.cache_dir:
            ckey = hashlib.sha256(json.dumps(body_obj, sort_keys=True).encode()).hexdigest()
            cpath = os.path.join(self.cache_dir, ckey + ".txt")
            if os.path.exists(cpath):
                self.cache_hits += 1
                with open(cpath, "r") as f:
                    return f.read()
        payload = json.dumps(body_obj).encode()
        last = None
        for attempt in range(retries):
            try:
                req = urllib.request.Request(
                    self.url, data=payload,
                    headers={"Content-Type": "application/json",
                             "Authorization": f"Bearer {self.api_key}"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    body = json.loads(r.read().decode())
                u = body.get("usage") or {}
                self.prompt_tokens += int(u.get("prompt_tokens", 0) or 0)
                self.completion_tokens += int(u.get("completion_tokens", 0) or 0)
                self.n_calls += 1
                msg = body["choices"][0]["message"]
                # reasoning models (e.g. gpt-oss via vllm's reasoning parser) can return content=None when
                # generation ends inside the reasoning channel -> fall back so downstream never sees None
                content = msg.get("content") or msg.get("reasoning_content") or ""
                if cpath is not None:
                    self.cache_misses += 1
                    try:
                        with open(cpath, "w") as f:
                            f.write(content)
                    except Exception:
                        pass
                return content
            except urllib.error.HTTPError as exc:
                # 4xx = client error. First try to SELF-HEAL a rejected/deprecated param (drop or rename it,
                # persist for later calls), then retry; otherwise surface the body and stop.
                last = exc
                if 400 <= exc.code < 500:
                    try:
                        body_txt = exc.read().decode()[:600]
                    except Exception:
                        body_txt = ""
                    low = body_txt.lower()
                    healed = False
                    for p in ("temperature", "seed", "top_p"):
                        if p not in self.drop_params and (("`%s`" % p) in body_txt or (p in low and any(
                                w in low for w in ("deprecat", "unsupport", "not support", "unknown",
                                "unexpected", "not allowed", "does not support", "cannot be",
                                "must be", "invalid", "positive", "not permitted", "unrecognized")))):
                            self.drop_params.add(p); healed = True
                    if "max_tokens" not in self.drop_params and "max_completion_tokens" in low:
                        self.drop_params.add("max_tokens"); healed = True
                    if healed:
                        body_obj = self._build_body(messages)
                        payload = json.dumps(body_obj).encode()
                        continue  # retry with the offending param dropped/renamed
                    raise RuntimeError(f"LLM HTTP {exc.code} (client error, not retried): {body_txt}")
                time.sleep(min(2 ** attempt, 15))
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last = exc
                time.sleep(min(2 ** attempt, 15))
        raise RuntimeError(f"LLM call failed after {retries} retries: {last}")


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Pull the first balanced JSON object out of an LLM reply."""
    if not isinstance(text, str):   # defensive: a None/odd reply must not crash the whole run
        return None
    text = L.strip_think_tags(text)
    for candidate in L.extract_json_candidates(text):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def design_metrics(rj: Dict[str, Any], rule_sequence) -> Dict[str, Any]:
    """Cost/complexity metrics beyond reward: component count, total volume (capsule links),
    and a structural-diversity proxy. Lets us judge a design's COST, not just its speed —
    an agent design may match GLSO's reward with fewer/cheaper parts."""
    links = rj.get("links") or []
    n = rj.get("link_count") or len(links)
    vol = 0.0
    for lk in links:
        r = lk.get("radius"); ln = lk.get("length")
        if isinstance(r, (int, float)) and isinstance(ln, (int, float)):
            vol += math.pi * r * r * ln + (4.0 / 3.0) * math.pi * r ** 3  # capsule = cylinder + 2 caps
    seq = list(rule_sequence)
    return {"n_components": n, "total_volume": round(vol, 5) if vol else None,
            "graph_nodes": rj.get("graph_node_count"), "n_distinct_rules": len(set(seq)),
            "seq_len": len(seq)}


# ------------------------------------------------------------------------- Tools
class DesignTools:
    """Wraps reusable llm_optimizer evaluation/repair primitives as agent tools."""

    def __init__(self, *, repo_root: Path, grammar_file: str, task_name: str,
                 score_mode: str, mpc_procs: int, opt_seed: int, no_noise: bool,
                 max_rule_seq_len: int, ablate=None, warm_start_k: int = 0, resume_path=None):
        self.repo_root = repo_root
        self.grammar_file = grammar_file
        self.task_name = task_name
        self.score_mode = L.normalize_score_mode(score_mode)
        self.mpc_procs = mpc_procs
        self.opt_seed = opt_seed
        self.no_noise = no_noise
        self.max_rule_seq_len = max_rule_seq_len
        self.ablate = set(ablate or [])  # disabled tools: localsearch / graft / escape / randomseed / memory / vlm / stagnation
        self.warm_start_k = warm_start_k  # cross-run memory: # past elites to preload (0 = off)
        self.resume_path = resume_path    # continue-explore: prior-run checkpoint to resume from
        self.context = L.build_rule_search_context(repo_root, grammar_file)
        self.rules = self.context["rules"]
        self.rule_names = self.context["rule_names"]
        self.eval_cache: Dict[Tuple[int, ...], Dict[str, Any]] = {}
        self.archive: List[Dict[str, Any]] = []
        # optional learned VALUE-GATE: screen candidate mutations with a terrain-conditioned reward model
        # so the SAME MPC budget evaluates the best-of-a-larger-pool. Env VALUE_GATE=1 (default ckpt) or a
        # path to a valuefn_np.npz. Torch-free (numpy) so it runs inside the RoboGrammar container.
        self.gate = None
        self.gate_over = float(os.environ.get("VALUE_GATE_OVER", "4"))     # over-generate factor
        self.gate_explore = float(os.environ.get("VALUE_GATE_EXPLORE", "0.25"))  # + explore*std (UCB-ish)
        self.gate_mode = os.environ.get("VALUE_GATE_MODE", "topn")         # topn | threshold
        self.gate_skipped = 0     # designs screened out below tau (threshold mode) — NOT MPC'd, NOT budget
        self.gate_screened = 0    # total designs the gate scored
        self._terr_short = {"FlatTerrainTask": "flat", "RidgedTerrainTask": "ridged",
                            "WallTerrainTask": "wall", "FrozenLakeTask": "lake",
                            "NewGapTerrainTask": "gap", "NewRidgedTerrainTask": "ridged"}.get(task_name, "flat")
        _vg = os.environ.get("VALUE_GATE", "")
        if _vg and "localsearch" not in self.ablate:
            try:
                _vfdir = os.path.join(
                    os.environ.get("DESIGNBENCH_ROOT", os.path.dirname(os.path.abspath(__file__))),
                    "valuefn")
                if _vfdir not in sys.path:
                    sys.path.insert(0, _vfdir)
                from vf_gate import ValueGate
                self.gate = ValueGate(npz=(None if _vg in ("1", "on", "default") else _vg))
                print(f"[value-gate] active: over={self.gate_over}x explore={self.gate_explore} "
                      f"terrain={self._terr_short} members={self.gate.M}", flush=True)
            except Exception as exc:
                print(f"[value-gate] disabled (load failed: {type(exc).__name__}: {exc})", flush=True)
                self.gate = None

        # optional GOOD-DESIGN RECIPE prior ("hardness"): bias neighbor selection toward the structural
        # features + rules that correlate with high reward (from good_design_analysis.py -> good_recipe.json).
        # Model-INDEPENDENT (no value-net), so it helps even when the surrogate is miscalibrated for this LLM.
        # Env RECIPE_PRIOR=1 (weight via RECIPE_WEIGHT). Composes with or without the value-gate.
        self.recipe = None
        self.recipe_weight = float(os.environ.get("RECIPE_WEIGHT", "0.5"))
        self._fav = set()
        if os.environ.get("RECIPE_PRIOR", "") and "localsearch" not in self.ablate:
            try:
                _rp = os.path.join(
                    os.environ.get("DESIGNBENCH_ROOT", os.path.dirname(os.path.abspath(__file__))),
                    "valuefn", "good_recipe.json")
                self.recipe = json.load(open(_rp))
                self._fav = set(self.recipe.get("favored_rules", []))
                print(f"[recipe-prior] active: weight={self.recipe_weight} favored_rules={sorted(self._fav)}", flush=True)
            except Exception as exc:
                print(f"[recipe-prior] disabled ({type(exc).__name__}: {exc})", flush=True)
                self.recipe = None

    def _recipe_score(self, seq: List[int], struct: Dict[str, Any]) -> float:
        """0..1 match to the good-design recipe: favored rules present + struct features inside the winners'
        IQR band. Used to bias local search toward the winning structural region (model-independent 'hardness')."""
        if not self.recipe:
            return 0.0
        rb = (len([r for r in set(seq) if r in self._fav]) / max(1, len(self._fav))) if self._fav else 0.0
        st = struct or {}
        keys = [("seq_len", len(seq)), ("n_components", st.get("n_components")),
                ("n_distinct_rules", st.get("n_distinct_rules") or len(set(seq)))]
        sb, m = 0.0, 0
        for k, v in keys:
            band = self.recipe.get(k)
            if band and v is not None:
                lo, hi = band
                if lo <= v <= hi:
                    sb += 1.0
                else:
                    d = (lo - v) if v < lo else (v - hi)
                    sb += max(0.0, 1.0 - d / max(1.0, hi - lo + 1))
                m += 1
        sb = sb / m if m else 0.0
        return 0.5 * rb + 0.5 * sb

    # -- cheap, no simulation -------------------------------------------------
    def inspect_grammar(self) -> Dict[str, Any]:
        return {
            "num_rules": len(self.rules),
            "rules": [{"index": i, "name": self.rule_names[i],
                       "effect": L.describe_rule_effect(self.rule_names[i])}
                      for i in range(len(self.rules))],
            "note": "Build a sequence starting from rule 0; close all nonterminals; avoid self-collision.",
        }

    def validate(self, rule_sequence: List[int]) -> Dict[str, Any]:
        a = L.analyze_rule_sequence_with_context(context=self.context, rule_sequence=rule_sequence)
        rj = a.get("robot_json_data") or {}
        dm = design_metrics(rj, rule_sequence)
        return {
            "valid": bool(a["ok"] and rj.get("valid", False)),
            "legal_prefix": rj.get("executed_rule_sequence", []),
            "available_next_actions": rj.get("available_actions_at_failure", []),
            "remaining_nonterminals": rj.get("remaining_nonterminal_count"),
            "has_nonterminals": rj.get("has_nonterminals"),
            "structural_score": rj.get("structural_score"),
            "error": a.get("error"),
            # cheap pre-MPC struct features for the value-gate (no simulation)
            "_struct": {"seq_len": dm.get("seq_len"), "n_distinct_rules": dm.get("n_distinct_rules"),
                        "n_components": dm.get("n_components"), "total_volume": dm.get("total_volume"),
                        "link_count": rj.get("link_count"), "graph_node_count": rj.get("graph_node_count"),
                        "self_collision": 1 if rj.get("self_collision") else 0},
        }

    def repair(self, rule_sequence: List[int]) -> Dict[str, Any]:
        res = L.locally_repair_and_complete_rule_sequence(
            repo_root=self.repo_root, grammar_file=self.grammar_file,
            proposed_rule_sequence=rule_sequence,
            max_total_steps=self.max_rule_seq_len, beam_width=8,
            max_extra_steps=20, max_actions_per_state=8)
        rj = (res.get("analysis") or {}).get("robot_json_data") or {}
        return {
            "repaired_sequence": res.get("rule_sequence"),
            "completion_found": res.get("completion_found"),
            "valid": bool(rj.get("valid", False)),
            "source": res.get("source"),
        }

    # -- costly: spends one evaluation budget --------------------------------
    def evaluate(self, rule_sequence: List[int]) -> Dict[str, Any]:
        key = tuple(rule_sequence)
        if key in self.eval_cache:
            out = dict(self.eval_cache[key]); out["cached"] = True
            return out
        try:
            res = L.evaluate_rule_sequence_locally(
                repo_root=self.repo_root, rule_sequence=rule_sequence,
                task_name=self.task_name, grammar_file=self.grammar_file,
                mpc_procs=self.mpc_procs, opt_seed=self.opt_seed,
                no_noise=self.no_noise, score_mode=self.score_mode)
        except Exception as exc:
            return {"valid": False, "reward": None, "error": f"{type(exc).__name__}: {exc}"}
        rj = res.get("robot_json_data") or {}
        score = L.get_actual_score(rj, fallback_mode=self.score_mode)
        out = {
            "valid": bool(rj.get("valid", False)),
            "score_mode": self.score_mode,
            "reward": L.normalize_optional_float(res.get("actual_reward")),
            "fitness": L.normalize_optional_float(res.get("actual_fitness")),
            "score": score,
            "robot_summary": {k: rj.get(k) for k in
                              ("link_count", "graph_node_count", "self_collision",
                               "forward_velocity_mean", "structural_score")},
            "cached": False,
        }
        out["metrics"] = design_metrics(rj, rule_sequence)
        self.eval_cache[key] = out
        # log every REAL MPC eval (terrain, rule_sequence, reward + cost metrics) for analysis / value-fn training
        try:
            vf = os.environ.get("VALUEFN_LOG", os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "value_fn_data", "mpc_evals.jsonl"))
            os.makedirs(os.path.dirname(vf), exist_ok=True)
            m = out["metrics"]; rw = out["reward"]
            rpv = round(rw / m["total_volume"], 4) if (rw and m["total_volume"]) else None
            rpc = round(rw / m["n_components"], 4) if (rw and m["n_components"]) else None
            # value-net prediction vs TRUE reward gap (only when a gate is loaded) — lets us monitor how well
            # the surrogate calibrates on the designs actually simulated, esp. whether it under-predicts winners.
            pred_reward = pred_gap = None
            if getattr(self, "gate", None) is not None and rw is not None:
                try:
                    rs = out["robot_summary"]
                    _st = {"seq_len": len(rule_sequence), "n_distinct_rules": m["n_distinct_rules"],
                           "n_components": m["n_components"], "total_volume": m["total_volume"],
                           "link_count": rs.get("link_count"), "graph_node_count": rs.get("graph_node_count"),
                           "self_collision": rs.get("self_collision")}
                    _pm, _ps = self.gate.predict(list(rule_sequence), self._terr_short, _st)
                    pred_reward = round(float(_pm), 4); pred_gap = round(pred_reward - rw, 4)
                except Exception:
                    pass
            with open(vf, "a") as _vf:
                _vf.write(json.dumps({"task": self.task_name, "opt_seed": self.opt_seed,
                                      "rule_sequence": list(rule_sequence),
                                      "reward": rw, "fitness": out["fitness"], "score": score,
                                      "pred_reward": pred_reward, "pred_gap": pred_gap,
                                      "valid": out["valid"], "n_components": m["n_components"],
                                      "total_volume": m["total_volume"], "reward_per_volume": rpv,
                                      "reward_per_component": rpc, "n_distinct_rules": m["n_distinct_rules"],
                                      "run": os.environ.get("ABL_RUN", ""), "robot": out["robot_summary"]}) + "\n")
        except Exception:
            pass
        # update elite archive
        rec = {"rule_sequence": list(rule_sequence), "actual_score": score,
               "actual_reward": out["reward"], "actual_fitness": out["fitness"],
               "robot_json_data": rj, "reasoning": None}
        entry = L.make_elite_archive_entry(rec)
        if entry is not None:
            self.archive = L.merge_elite_archive(self.archive, [entry], elite_k=8)
        return out

    def get_best(self, k: int = 5) -> Dict[str, Any]:
        top = self.archive[:k]
        return {"count": len(self.archive),
                "best": [{"rule_sequence": e["rule_sequence"],
                          "score": e.get("actual_score"),
                          "reward": e.get("actual_reward"),
                          "motif": L.summarize_rule_sequence_motif(
                              e["rule_sequence"], self.rule_names)} for e in top]}

    # -- grammar-aware local search (mutation operators, zero simulation) ------
    def _state_after(self, prefix: List[int]):
        """Replay a prefix through the grammar; return the resulting graph, or None if illegal."""
        rd = self.context["rd"]; rules = self.rules
        gam = self.context["get_applicable_matches"]
        graph = self.context["make_initial_graph"]()
        for a in prefix:
            if a < 0 or a >= len(rules):
                return None
            matches = list(gam(rules[a], graph))
            if not matches:
                return None
            graph = rd.apply_rule(rules[a], graph, matches[0])
        return graph

    def legal_next_actions(self, prefix: List[int]) -> List[int]:
        """Rule indices that are applicable at the state reached by `prefix` (free, no MPC)."""
        graph = self._state_after(prefix)
        if graph is None:
            return []
        gam = self.context["get_applicable_matches"]; rules = self.rules
        return [i for i in range(len(rules)) if list(gam(rules[i], graph))]

    def random_complete(self, prefix: List[int], rng) -> Optional[List[int]]:
        """Random LEGAL rollout from `prefix` until all nonterminals close (or length cap)."""
        rd = self.context["rd"]; rules = self.rules
        gam = self.context["get_applicable_matches"]
        has_nt = self.context["has_nonterminals"]
        graph = self._state_after(prefix)
        if graph is None:
            return None
        seq = list(prefix)
        while has_nt(graph) and len(seq) < self.max_rule_seq_len:
            legal = [i for i in range(len(rules)) if list(gam(rules[i], graph))]
            if not legal:
                break
            a = rng.choice(legal)
            graph = rd.apply_rule(rules[a], graph, list(gam(rules[a], graph))[0])
            seq.append(a)
        return seq

    def _mutate_one(self, parent: List[int], op: str, rng, donors) -> Optional[List[int]]:
        """One mutation operator applied to `parent`, completed into a legal rollout."""
        n = len(parent)
        if n < 2:
            return self.random_complete([0], rng)
        if op == "point":  # swap a different legal action at a branch point, then regrow
            cut = rng.randint(1, n - 1)
            prefix = list(parent[:cut])
            legal = [a for a in self.legal_next_actions(prefix) if a != parent[cut]]
            if legal:
                prefix.append(rng.choice(legal))
            return self.random_complete(prefix, rng)
        if op == "graft" and donors:  # splice a donor elite's tail onto this prefix where legal
            cut = rng.randint(1, n - 1)
            prefix = list(parent[:cut])
            donor = donors[rng.randrange(len(donors))]
            for a in donor:
                if a in self.legal_next_actions(prefix):
                    prefix.append(a)
            return self.random_complete(prefix, rng)
        # default 'regrow': keep a prefix core, randomly regrow the rest
        cut = rng.randint(1, n - 1)
        return self.random_complete(list(parent[:cut]), rng)

    def neighbors(self, parent: List[int], n: int, rng, donors=None) -> List[List[int]]:
        """Up to n DISTINCT, valid, not-yet-evaluated local mutations of `parent`.
        With the value-gate ON, over-generate n*gate_over valid candidates and return the n with the
        highest predicted reward (+ explore*std) — so the SAME downstream MPC budget evaluates the best
        of a larger pool. Gate scoring is free (numpy, no simulation); only validate() builds graphs."""
        out: List[Tuple[List[int], Dict[str, Any]]] = []   # (child, cheap struct feats)
        seen = set()
        ops = ["regrow", "point"]
        if donors and "graft" not in self.ablate:
            ops.append("graft")
        target = max(n, int(round(n * self.gate_over))) if (self.gate or self.recipe) else n
        tries = 0
        while len(out) < target and tries < target * 6:
            tries += 1
            child = self._mutate_one(parent, rng.choice(ops), rng, donors)
            if not child:
                continue
            key = tuple(child)
            if key in seen or key in self.eval_cache:
                continue
            seen.add(key)
            v = self.validate(child)
            if v.get("valid"):
                out.append((child, v.get("_struct")))
        if (self.gate or self.recipe) and len(out) > 0:
            try:
                rec = [self._recipe_score(c, st) for c, st in out] if self.recipe else [0.0] * len(out)
                base = None
                if self.gate:
                    mu, sd = self.gate.predict_batch([(c, st) for c, st in out], self._terr_short)
                    base = [float(mu[i] + self.gate_explore * sd[i]) for i in range(len(out))]  # value-net UCB
                    score = [base[i] + self.recipe_weight * rec[i] for i in range(len(out))]     # + recipe prior
                else:
                    score = rec                                # no value-net: rank by model-independent recipe
                order = sorted(range(len(out)), key=lambda i: -score[i])
                if self.gate and self.gate_mode == "threshold":
                    # skip designs whose VALUE-NET score is below tau -> NOT simulated, NOT charged to budget.
                    # (threshold cuts on the value-net score, not the recipe bonus.) tau: adaptive or fixed.
                    tau = self._gate_tau()
                    keep = [i for i in order if base[i] >= tau][:n]
                    if not keep:                             # fallback: never stall, sim the least-bad one
                        keep = order[:1]
                    self.gate_skipped += (len(out) - len(keep))
                    self.gate_screened += len(out)
                    return [out[i][0] for i in keep]
                # topn / recipe-only: same MPC count, best-of-a-larger-pool by the blended score
                self.gate_screened += len(out)
                return [out[i][0] for i in order[:n]]
            except Exception:
                pass
        return [c for c, _ in out][:n]

    def _gate_tau(self) -> float:
        """Adaptive skip threshold for the value-gate. VALUE_GATE_TAU sets an absolute floor; otherwise
        tau = best_reward_so_far - VALUE_GATE_MARGIN (default 0.6). Early on best is low so few are skipped;
        as the elite improves the bar rises and more mediocre designs are screened out for free."""
        fixed = os.environ.get("VALUE_GATE_TAU_FIXED", "")
        if fixed != "":                                       # exact threshold, no drift (user: "tau=5.2")
            return float(fixed)
        floor = os.environ.get("VALUE_GATE_TAU", "")
        margin = float(os.environ.get("VALUE_GATE_MARGIN", "0.6"))
        best = None
        if self.archive:
            best = self.archive[0].get("actual_reward")
        adaptive = (best - margin) if best is not None else -1e9
        if floor != "":
            return max(float(floor), adaptive)
        return adaptive

    def diversity_burst(self, n: int, rng) -> List[List[int]]:
        """EXPLORATION tool: when local search has converged to similar designs, generate
        structurally DISTANT (novel) valid designs to jump out of the rule-sequence basin.
        Free (no LLM, no re-sim). Novelty = max rule-set distance from the current elites."""
        elites = [set(e["rule_sequence"]) for e in self.archive[:8] if e.get("rule_sequence")]
        cands, seen = [], set()
        for _ in range(n * 8):
            seq = self.random_complete([0], rng)
            if not seq:
                continue
            key = tuple(seq)
            if key in seen or key in self.eval_cache:
                continue
            if not self.validate(seq).get("valid"):
                continue
            seen.add(key)
            s = set(seq)
            nov = 1.0 if not elites else min(1 - len(s & e) / max(1, len(s | e)) for e in elites)
            cands.append((nov, seq))
        cands.sort(key=lambda x: x[0], reverse=True)  # most novel first
        return [seq for _, seq in cands[:n]]

    def archive_feature_summary(self, k: int = 8) -> List[Dict[str, Any]]:
        """Reward-vs-structure rows so the LLM can do verbal credit assignment (a 'verbal surrogate')."""
        rows = []
        for e in self.archive[:k]:
            rj = e.get("robot_json_data") or {}
            rows.append({
                "reward": round(e.get("actual_reward") or 0.0, 3),
                "links": rj.get("link_count"),
                "nodes": rj.get("graph_node_count"),
                "self_collision": rj.get("self_collision"),
                "len": len(e["rule_sequence"]),
                "rule_sequence": e["rule_sequence"],
            })
        return rows

    def vlm_terrain_hint(self) -> str:
        """VLM (vision) morphology hint for THIS terrain, precomputed by make_vlm_hints.py from a
        rendered side-profile image. A tool that uses the terrain IMAGE; '' if ablated/unavailable."""
        if "vlm" in self.ablate:
            return ""
        try:
            p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "value_fn_data", "vlm_hints.json")
            return json.load(open(p)).get(self.task_name, "") or ""
        except Exception:
            return ""

    def warm_start(self) -> int:
        """Cross-run MEMORY tool: preload the elite archive with the best PAST designs for THIS
        terrain (from value_fn_data/mpc_evals.jsonl). Costs 0 budget (uses logged rewards) so a new
        run doesn't restart from scratch. Off unless warm_start_k>0. Returns # designs added."""
        k = self.warm_start_k
        if k <= 0:
            return 0
        try:
            p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "value_fn_data", "mpc_evals.jsonl")
            if not os.path.exists(p):
                return 0
            best: Dict[Tuple[int, ...], Tuple[float, Dict[str, Any]]] = {}
            for line in open(p):
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                if e.get("task") != self.task_name or not e.get("valid"):
                    continue
                seq = tuple(int(x) for x in (e.get("rule_sequence") or []))
                r = e.get("reward")
                if not seq or r is None:
                    continue
                if seq not in best or r > best[seq][0]:
                    best[seq] = (r, e)
            top = sorted(best.items(), key=lambda kv: kv[1][0], reverse=True)[:k]
            added = 0
            for seq, (r, e) in top:
                rj = {"valid": True, "link_count": e.get("n_components")}
                rec = {"rule_sequence": list(seq), "actual_score": r, "actual_reward": r,
                       "actual_fitness": e.get("fitness"), "robot_json_data": rj, "reasoning": "warm-start"}
                entry = L.make_elite_archive_entry(rec)
                if entry is not None:
                    self.archive = L.merge_elite_archive(self.archive, [entry], elite_k=12)
                    added += 1
            return added
        except Exception:
            return 0

    def save_checkpoint(self, path: str) -> bool:
        """Persist the search MEMORY (elite archive + eval cache + best) so a LATER run can CONTINUE
        from here instead of restarting -- sustainable, resumable design."""
        try:
            cache = {",".join(str(x) for x in k): {"score": v.get("score"), "reward": v.get("reward"),
                     "valid": v.get("valid")} for k, v in self.eval_cache.items()}
            data = {"task": self.task_name, "archive": self.archive, "eval_cache": cache,
                    "n_evaluated": len(self.eval_cache)}
            with open(path, "w") as f:
                json.dump(data, f, default=str)
            return True
        except Exception:
            return False

    def load_checkpoint(self, path: str) -> int:
        """Continue-explore tool: restore the elite archive + eval cache from a prior run's checkpoint,
        so iteration RESUMES instead of restarting from scratch. Returns # elites restored."""
        try:
            if not path or not os.path.exists(path):
                return 0
            d = json.load(open(path))
            if d.get("task") and d["task"] != self.task_name:
                return 0  # never mix terrains
            self.archive = d.get("archive") or []
            for k, v in (d.get("eval_cache") or {}).items():
                try:
                    key = tuple(int(x) for x in k.split(",") if x != "")
                except Exception:
                    continue
                if key:  # mark as cached so resumed search never re-simulates a known design
                    self.eval_cache[key] = {"score": v.get("score"), "reward": v.get("reward"),
                                            "valid": v.get("valid"), "fitness": None,
                                            "robot_summary": {}, "metrics": {}, "cached": True}
            return len(self.archive)
        except Exception:
            return 0


# -------------------------------------------------------------------- ReAct loop
SYSTEM_PROMPT = """You are DesignAgent, an autonomous agent that designs robot morphologies for
RoboGrammar. A design is a rule_sequence: a list of 0-based integers (starting at rule 0) that builds
a robot; an MPC simulation then scores how fast it moves on the terrain (its reward). Your goal: reach
the HIGHEST-reward design you can before the evaluation budget runs out.

You act by calling ONE tool per turn. Reply with ONLY a JSON object:
  {"thought": "<=25 words", "tool": "<name>", "args": {...}}

TOOLS  (free = no budget cost; COST = spends your simulation budget):
- inspect_grammar {}                          free    rule indices / names / effects (call once, early)
- analyze {}                                  free    reward-vs-structure table of your elites -> reason
                                                       about which features (links/nodes/topology) help
- get_best {"k": 5}                           free    your current best designs + scores
- evaluate {"rule_sequence":[...]}            COST 1  simulate ONE specific design YOU reasoned out from
                                                       the grammar (auto-repaired if illegal). Your crafted
                                                       designs are better starting points than random ones.
- diversify {"n": 4}                          COST<=n  generate n novel designs (recombined from your best
                                                       elites once you have them), SCORE them, return ranked
- local_search {"elite":0,"neighbors":6,"rounds":4}   COST<=neighbors*rounds   grammar-aware HILL-CLIMB:
                                                       mutate the chosen design ("elite" index OR
                                                       "rule_sequence"), simulate its neighbors, climb to
                                                       the best -- with rounds>1 AUTOMATICALLY repeat from
                                                       the new best for up to `rounds` hills in ONE call
                                                       (stops early if a round doesn't improve). THIS is
                                                       what carries reward from ~4 up to 5-6.
- finish {}                                            stop

STRATEGY (the winning recipe: many good STARTING designs -> DEEP local_search):
1. inspect_grammar once. Then CONSTRUCT and `evaluate` SEVERAL specific designs you reason out from the
   rules -- a hand-built design (legs, joints, symmetry) is a far better local_search starting point than
   a random one, so generate many candidate topologies, not just one or two.
2. EXPLOIT HARD: take your best design and local_search it with rounds=4-5, then local_search the NEW best
   again and again. Deep exploitation is what carries reward to 5-6. Spend most budget here.
3. ESCAPE when local_search stalls: analyze which structures help, CONSTRUCT another promising topology
   (evaluate it), or diversify, then local_search THAT deeply.
Alternate between crafting/evaluating new candidate designs and deeply local_search-ing the best ones.
REWARD IS THE GOAL: use the FULL budget across many craft->local_search cycles. Never finish early."""


def run_agent(*, tools: DesignTools, llm: LLMClient, budget: int, max_steps: int,
              explore_seed: int = 0, logf=None) -> Dict[str, Any]:
    """Agentic ReAct loop: the LLM ORCHESTRATES a library of morphology-search operators -- explore
    (diversify), exploit (local_search hill-climb) and reflect (analyze/get_best) -- choosing ONE tool
    per turn. Unlike the fixed memetic pipeline, the SCHEDULE of explore/exploit/escape is decided by
    the agent itself. The powerful operators (grammar-aware local search) are exposed AS TOOLS, so the
    agent stays in control yet still climbs past the ~4.0 plateau that lone LLM proposals hit.
    Reproducible: mutation operators use random.Random(explore_seed); LLM proposals via --llm-seed."""
    rng = random.Random(explore_seed)
    hint = tools.vlm_terrain_hint()
    hint_txt = f"\nTerrain hint (from a vision model): {hint}" if hint else ""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.append({"role": "user", "content":
                     f"Task: {tools.task_name}. Evaluation budget: {budget} simulations. "
                     f"Score mode: {tools.score_mode}.{hint_txt}\nBegin."})
    spent = 0
    steps = 0
    best = {"score": None, "rule_sequence": None}
    since_costed = 0
    tool_counts: Dict[str, int] = {}

    def log(obj):
        logf.write(json.dumps(obj) + "\n"); logf.flush()

    def _bump(seq, e, source):
        """Record an eval result: update global best + persist best_live.json on improvement."""
        nonlocal best
        sc = e.get("score")
        if sc is not None and (best["score"] is None or sc > best["score"]):
            best = {"score": sc, "rule_sequence": list(seq), "reward": e.get("reward")}
            try:
                with open(os.path.join(os.path.dirname(logf.name), "best_live.json"), "w") as bf:
                    json.dump({"score": sc, "reward": e.get("reward"),
                               "rule_sequence": list(seq), "eval": spent, "source": source}, bf)
            except Exception:
                pass

    def _resolve_parent(args):
        """The design a local_search/evaluate refers to: explicit sequence, elite index, or current best."""
        if args.get("rule_sequence"):
            seq = [int(x) for x in args["rule_sequence"]]
            if not tools.validate(seq).get("valid"):
                seq = tools.repair(seq).get("repaired_sequence") or seq
            return seq or None
        if "elite" in args:
            i = int(args.get("elite") or 0)
            arc = tools.archive
            if arc and 0 <= i < len(arc):
                return list(arc[i]["rule_sequence"])
        return list(best["rule_sequence"]) if best["rule_sequence"] else None

    while spent < budget and steps < max_steps:
        steps += 1
        try:
            reply = llm.chat(messages)
        except RuntimeError as exc:  # LLM unreachable / context overflow -> finalize gracefully, keep best
            log({"step": steps, "error": "llm_call_failed", "detail": str(exc)[:200], "spent": spent})
            break
        action = extract_json(reply)
        if not action or "tool" not in action:
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content":
                             'Invalid format. Reply ONLY a JSON object with "tool" and "args".'})
            log({"step": steps, "error": "unparseable", "raw": reply[:300]})
            continue

        tool = action.get("tool")
        args = action.get("args") or {}
        thought = action.get("thought", "")
        tool_counts[tool] = tool_counts.get(tool, 0) + 1
        costed = False
        obs: Dict[str, Any]
        try:
            if tool == "inspect_grammar":
                obs = tools.inspect_grammar()
            elif tool == "diversify":
                # explore-AND-screen in ONE call. Once we have a decent elite, GROUND the novel designs in
                # the best elites (recombine/mutate them) instead of pure random -- random rule sequences
                # almost all score ~4.0 (a budget sink), elite recombinations carry real structure.
                n = max(1, int(args.get("n", 4)))
                elites = [e["rule_sequence"] for e in tools.archive[:6] if e.get("rule_sequence")]
                cands = []
                if elites and best["score"] is not None and best["score"] > 4.3:
                    for i in range(n * 2):
                        parent = elites[i % len(elites)]
                        kids = tools.neighbors(list(parent), 1, rng, elites)  # graft/regrow across elites
                        cands.extend(kids)
                        if len(cands) >= n:
                            break
                if len(cands) < n:
                    cands.extend(tools.diversity_burst(n - len(cands), rng))  # top up with random novelty
                scored = []
                for s in cands[:n]:
                    if spent >= budget:
                        break
                    e = tools.evaluate(s)
                    if not e.get("cached"):
                        spent += 1; costed = True
                    if e.get("score") is not None:
                        scored.append({"rule_sequence": list(s), "score": round(e["score"], 4)})
                        _bump(s, e, "diversify")
                scored.sort(key=lambda x: x["score"], reverse=True)
                obs = {"scored_seeds": scored, "global_best_score": best["score"],
                       "note": "novel designs (grounded in your elites), ALREADY SCORED -- local_search the best"}
            elif tool == "analyze":
                obs = {"archive_features": tools.archive_feature_summary(8),
                       "hint": "which link/node/topology features raise reward? design toward them"}
            elif tool == "get_best":
                obs = tools.get_best(int(args.get("k", 5)))
            elif tool == "evaluate":
                seq = _resolve_parent(args)
                if not seq:
                    obs = {"error": "no rule_sequence given"}
                else:
                    e = tools.evaluate(seq)
                    if not e.get("cached"):
                        spent += 1; costed = True
                    _bump(seq, e, "evaluate")
                    obs = {"rule_sequence": seq, "reward": e.get("reward"), "score": e.get("score"),
                           "valid": e.get("valid"), "cached": e.get("cached"),
                           "robot": e.get("robot_summary")}
            elif tool == "local_search":
                parent = _resolve_parent(args)
                if not parent:
                    obs = {"error": "no design to search -- diversify or evaluate one first"}
                else:
                    nn = max(1, int(args.get("neighbors", 6)))
                    rounds = max(1, min(int(args.get("rounds", 3)), 8))  # multi-round hill-climb in ONE LLM call (default thick)
                    cur = list(parent); cur_best = None; total_eval = 0; hist = []
                    for _r in range(rounds):
                        if spent >= budget:
                            break
                        k = max(1, min(nn, budget - spent))
                        donors = [e["rule_sequence"] for e in tools.archive[:6]
                                  if e.get("rule_sequence") and list(e["rule_sequence"]) != cur]
                        cands = tools.neighbors(cur, k, rng, donors or None)
                        scored = []
                        for c in cands:
                            if spent >= budget:
                                break
                            e = tools.evaluate(c)
                            if not e.get("cached"):
                                spent += 1; costed = True
                            if e.get("score") is not None:
                                scored.append((e["score"], list(c), e.get("reward")))
                                _bump(c, e, "local_search"); total_eval += 1
                        if not scored:
                            break
                        scored.sort(key=lambda x: x[0], reverse=True)
                        rb = scored[0]
                        hist.append(round(rb[0], 4))
                        if cur_best is None or rb[0] > cur_best:  # climbed -> move to the new hilltop
                            cur_best = rb[0]; cur = rb[1]
                        else:
                            break  # no improvement this round -> converged, stop (saves budget+tokens)
                    obs = {"parent": parent, "rounds_run": len(hist), "round_best_scores": hist,
                           "neighbors_per_round": nn, "evaluated": total_eval,
                           "final_best": cur, "final_best_score": cur_best,
                           "global_best_score": best["score"]}
            elif tool == "finish":
                if spent < int(budget * 0.9):  # guard against lazy early-finish -> waste of budget/reward
                    obs = {"refused": True, "spent": spent, "budget": budget,
                           "note": f"budget NOT spent ({spent}/{budget}); reward improves with more search. "
                                   "Keep going: local_search your best elite, or diversify to a new basin."}
                else:
                    log({"step": steps, "thought": thought, "tool": tool, "spent": spent})
                    break
            else:
                obs = {"error": f"unknown tool '{tool}'"}
        except Exception as exc:
            obs = {"error": f"{type(exc).__name__}: {exc}"}

        since_costed = 0 if costed else since_costed + 1
        nudge = ""
        if since_costed >= 4:
            nudge = (f" NUDGE: {since_costed} turns without spending budget ({spent}/{budget}) -- "
                     "local_search your best elite NOW to climb the reward.")
        log({"step": steps, "thought": thought, "tool": tool, "args": args,
             "obs": obs, "spent": spent, "best_score": best["score"], "nudge": bool(nudge)})
        # store a COMPACT action (not the verbose reasoning) so context can't blow past the model window
        messages.append({"role": "assistant",
                         "content": json.dumps({"thought": (thought or "")[:160], "tool": tool, "args": args})})
        messages.append({"role": "user", "content":
                         f"[budget {spent}/{budget}] observation: {json.dumps(obs)[:800]}{nudge}"})
        # keep context bounded but long enough for the agent to reason over recent designs (reward-relevant).
        # Token cost is ~98% re-sent prompt, so this trades some tokens for reward -- a deliberate choice.
        # Must NOT break gemma's strict user/assistant alternation: keep [system, task] then the last
        # complete (assistant,user) turns, beginning on an assistant turn.
        if len(messages) > 16:
            tail = messages[2:][-12:]
            if tail and tail[0]["role"] != "assistant":
                tail = tail[1:]
            messages = messages[:2] + tail

    return {"best": best, "evaluations_spent": spent, "steps": steps,
            "tool_counts": tool_counts, "archive": tools.get_best(10)}


# ----------------------------------------------- Explainable iterative agent (mode=agentx)
SYSTEM_ITER = """You are DesignAgent, a morphology design SCIENTIST for RoboGrammar. Each ITERATION you
form ONE clear hypothesis about which structure raises forward-locomotion reward, then propose a concrete
design to test it; an automatic grammar-aware local search then refines your proposal. You see your best
designs so far and a structural analysis -- be specific and BUILD ON what worked.

A design is a rule_sequence (0-based ints, starting at rule 0). Reply with ONLY a JSON object:
{"hypothesis":"<the structural idea you are testing and WHY, <=30 words>",
 "action": ONE of
    {"type":"craft","rule_sequence":[...]}            // test a NEW design you construct from the rules
    {"type":"refine","elite":0}                       // deepen search around an elite (0 = current best)
    {"type":"recombine","elite_a":0,"elite_b":1}}     // combine two elites' motifs
Use 'craft' to explore new topologies early; 'refine'/'recombine' to exploit once you have good elites.
A hand-built design (legs, joints, symmetry) is a better starting point than a random one."""


def build_system_iter(ablate=None) -> str:
    """Build the mode=agentx system prompt DYNAMICALLY so ABLATED actions are genuinely absent from what the
    LLM sees. With an empty ablate set this reproduces the frozen SYSTEM_ITER constant BYTE-FOR-BYTE (backward
    compat). 'refine' in ablate drops the refine action line + the "automatic grammar-aware local search then
    refines your proposal" promise + the 'refine' exploit hint. 'recomb' in ablate drops the recombine action
    line + the 'recombine' exploit hint. craft is NEVER ablated."""
    ab = set(ablate or [])
    no_refine = "refine" in ab
    no_recomb = "recomb" in ab
    lines = [
        "You are DesignAgent, a morphology design SCIENTIST for RoboGrammar. Each ITERATION you",
        "form ONE clear hypothesis about which structure raises forward-locomotion reward, then propose a concrete",
    ]
    # the "automatic ... local search then refines your proposal" promise is only truthful when the auto
    # local search (the free refine) actually runs -- drop it when 'refine' is ablated.
    if no_refine:
        lines.append("design to test it. You see your best")
    else:
        lines.append("design to test it; an automatic grammar-aware local search then refines your proposal. You see your best")
    lines += [
        "designs so far and a structural analysis -- be specific and BUILD ON what worked.",
        "",
        "A design is a rule_sequence (0-based ints, starting at rule 0). Reply with ONLY a JSON object:",
        '{"hypothesis":"<the structural idea you are testing and WHY, <=30 words>",',
        ' "action": ONE of',
        '    {"type":"craft","rule_sequence":[...]}            // test a NEW design you construct from the rules',
    ]
    if not no_refine:
        lines.append('    {"type":"refine","elite":0}                       // deepen search around an elite (0 = current best)')
    if not no_recomb:
        lines.append('    {"type":"recombine","elite_a":0,"elite_b":1}}     // combine two elites\' motifs')
    # exploit hint: only mention the actions that are still available
    if no_refine and no_recomb:
        lines.append("Use 'craft' to construct and test new topologies each iteration.")
    elif no_refine:
        lines.append("Use 'craft' to explore new topologies early; 'recombine' to exploit once you have good elites.")
    elif no_recomb:
        lines.append("Use 'craft' to explore new topologies early; 'refine' to exploit once you have good elites.")
    else:
        lines.append("Use 'craft' to explore new topologies early; 'refine'/'recombine' to exploit once you have good elites.")
    lines.append("A hand-built design (legs, joints, symmetry) is a better starting point than a random one.")
    return "\n".join(lines)


def evolution_summary(llm: LLMClient, reports: List[Dict[str, Any]], spent: int,
                      token_total: int, n_calls: int, task_name: str,
                      max_tokens: int = 400) -> str:
    """End-of-run retrospective: after an iterative run finishes, the agent reads its OWN optimization
    log and writes a short first-person summary of the whole search (one extra LLM call). This is the
    'evolution summary' -- the loop-level analogue of the per-step hypotheses -- and closes the
    interpretability story (the agent can verbalize not just each step but the whole trajectory).
    Returns the summary text ('' on failure). Token totals are passed in so a post-hoc call over a
    stored log reports the run's real usage rather than the summariser's fresh client."""
    from collections import Counter
    acts = Counter(r.get("action") for r in reports)
    vals = [r.get("best_after") for r in reports if r.get("best_after") is not None]
    best = max(vals) if vals else None
    first_best = next((r["iter"] for r in reports if r.get("best_after") == best), None)
    log_lines = []
    for r in reports:
        log_lines.append(f"iter {r['iter']}: [{r.get('action')}] {(r.get('hypothesis') or '')[:90]} "
                         f"-> best {r.get('best_after')}" + ("  (improved)" if r.get("improved") else ""))
    act_str = ", ".join(f"{k}x{v}" for k, v in acts.items())
    sys = ("You are DesignAgent, an agentic optimizer for RoboGrammar robot-morphology design. You have "
           "just finished one optimization run and are writing a short retrospective of it.")
    usr = (f"Task: {task_name} (reward = forward-locomotion distance; higher is better).\n"
           f"Your full optimization log (hypothesis -> action -> best-so-far):\n" + "\n".join(log_lines) +
           f"\n\nRun totals: {len(reports)} iterations, {spent} MPC evaluations, {token_total} LLM tokens "
           f"over {n_calls} calls. Actions used: {act_str}. Best reward {best}, first reached at "
           f"iteration {first_best}.\n\nWrite a concise first-person retrospective (4-6 sentences): your "
           "search strategy, which hypotheses/actions actually drove the improvements, how efficiently you "
           "used the evaluation budget and tokens, and one thing you would change. Plain prose, no lists.")
    try:
        _saved = llm.max_tokens
        llm.max_tokens = max_tokens
        out = llm.chat([{"role": "system", "content": sys}, {"role": "user", "content": usr}]).strip()
        llm.max_tokens = _saved
        return out
    except Exception:
        return ""


def run_agent_iter(*, tools: DesignTools, llm: LLMClient, budget: int, iterations: int,
                   ls_rounds: int, neighbors: int, explore_seed: int = 0, logf=None) -> Dict[str, Any]:
    """Explainable ITERATIVE agent: a FIXED number of hypothesis-driven iterations (consistent, never too
    few). Each iteration the LLM states a hypothesis + proposes a design (intelligence); an automatic deep
    local search refines it (reward, 0 LLM tokens); the (hypothesis -> result) pair is recorded (the
    interpretability layer that pure-LLM search lacks and pure optimization can't verbalize). Token cost is
    ~1 LLM call per iteration -- far cheaper than the free-form ReAct loop -- while exploration rounds stay
    constant. Reproducible via explore_seed (mutations) + --llm-seed (proposals)."""
    rng = random.Random(explore_seed)
    # ACTION-LEVEL ablation (craft is never ablated). 'refine' also disables the automatic free local search;
    # 'recomb' also blocks the graft operator so recombination cannot sneak in through auto-search donors.
    abl_no_refine = "refine" in tools.ablate
    abl_no_recomb = "recomb" in tools.ablate
    # BOUNDED-EXPLOITATION ablation (Design B, "blind-to-stagnation"): drop the archive-stagnation window
    # from the state summary Sigma so the policy loses the "when to stop refining" cue, while the full
    # craft/refine/recombine action menu stays intact (the policy is still ALLOWED to switch). Tests the
    # claim that the same locality diagnostic that makes refine worthwhile tells the policy when to escape.
    abl_no_stagnation = "stagnation" in tools.ablate
    # BOUNDED-EXPLOITATION ablation (Design A, "no-escape / refine-confined"): once the archive FIRST
    # stalls (a basin is deemed exhausted), latch into pure single-basin exploitation -- force `refine`
    # of the incumbent AND disable the cross-basin graft inside the auto local search -- so the search
    # can no longer ESCAPE that basin via a distant craft or a recombination. Directly exhibits the
    # single-basin plateau the Bounded-exploitation claim predicts once the stagnation-triggered escape
    # is removed (whereas `stagnation` above only removes the *signal*, leaving the tool-layer escape).
    abl_noescape = "noescape" in tools.ablate
    escape_locked = False
    if abl_no_recomb:
        tools.ablate.add("graft")  # effective: neighbours() gates graft behind 'graft' in self.ablate
    system_iter = build_system_iter(tools.ablate)
    hint = tools.vlm_terrain_hint()
    spent = 0
    best = {"score": None, "rule_sequence": None}
    reports: List[Dict[str, Any]] = []

    def log(o):
        logf.write(json.dumps(o) + "\n"); logf.flush()

    def _bump(seq, e):
        nonlocal best
        sc = e.get("score")
        if sc is not None and (best["score"] is None or sc > best["score"]):
            best = {"score": sc, "rule_sequence": list(seq), "reward": e.get("reward")}
            try:
                with open(os.path.join(os.path.dirname(logf.name), "best_live.json"), "w") as bf:
                    json.dump({"score": sc, "reward": e.get("reward"), "rule_sequence": list(seq),
                               "eval": spent}, bf)
            except Exception:
                pass

    def do_eval(seq):
        nonlocal spent
        if not seq:
            return None
        if not tools.validate(seq).get("valid"):
            seq = tools.repair(seq).get("repaired_sequence") or seq
        if not seq:
            return None
        e = tools.evaluate(seq)
        if not e.get("cached"):
            spent += 1
        _bump(seq, e)
        return e

    def deep_local_search(parent, max_evals, allow_graft=True):
        """Hill-climb up to ls_rounds OR until this iteration's eval share is used (keeps iteration
        count consistent). LLM-free; returns (best_score, best_seq, round_scores). allow_graft=False
        (Design A `noescape`) drops the cross-elite donors so search stays in a SINGLE basin."""
        nonlocal spent
        cur = list(parent); cur_best = None; hist = []; used = 0
        for _ in range(ls_rounds):
            if spent >= budget or used >= max_evals:
                break
            donors = [e["rule_sequence"] for e in tools.archive[:6]
                      if e.get("rule_sequence") and list(e["rule_sequence"]) != cur] if allow_graft else None
            k = max(1, min(neighbors, budget - spent, max_evals - used))
            cands = tools.neighbors(cur, k, rng, donors or None)
            scored = []
            for c in cands:
                if spent >= budget or used >= max_evals:
                    break
                e = tools.evaluate(c)
                if not e.get("cached"):
                    spent += 1; used += 1
                if e.get("score") is not None:
                    scored.append((e["score"], list(c))); _bump(c, e)
            if not scored:
                break
            scored.sort(key=lambda x: x[0], reverse=True)
            rb = scored[0]; hist.append(round(rb[0], 4))
            if cur_best is None or rb[0] > cur_best:
                cur_best = rb[0]; cur = rb[1]
            else:
                break  # converged this iteration
        return cur_best, cur, hist

    # cross-run MEMORY: optionally preload the best past designs as elites (warm-start / peak-reward mode);
    # the iterations then deep-search from a high-reward starting point. No-op when --warm-start 0 (cold).
    n_warm = tools.warm_start()
    if n_warm and tools.archive:
        e0 = tools.archive[0]
        best = {"score": e0.get("actual_score"), "rule_sequence": e0.get("rule_sequence"),
                "reward": e0.get("actual_reward")}
        log({"phase": "warmstart", "added": n_warm, "best": best["score"]})

    recent_hyps: List[str] = []
    stall = 0
    for it in range(1, iterations + 1):
        if spent >= budget:
            break
        ctx = {"best_designs": tools.get_best(3), "structure": tools.archive_feature_summary(6)}
        hint_txt = f"\nTerrain hint (vision model): {hint}" if hint else ""
        recent_txt = ("\nYour recent hypotheses (do NOT repeat these): " +
                      " || ".join(recent_hyps[-3:])) if recent_hyps else ""
        stall_txt = ""
        # `stagnation` ablation: keep counting `stall` internally (for the log) but NEVER surface the
        # archive-improvement/stagnation signal to the policy -> it cannot tell when a basin is exhausted.
        if stall >= 2 and best["score"] is not None and not abl_no_stagnation and not abl_noescape:
            recomb_tip = "" if abl_no_recomb else ", or 'recombine' two DIFFERENT elites"
            stall_txt = (f"\nSTUCK: reward has not improved past {best['score']:.3f} for {stall} iterations. "
                         f"Abandon small tweaks -- propose a STRUCTURALLY DIFFERENT topology (change the "
                         f"limb count, joint types, or body plan){recomb_tip}.")
        _acts = "/".join(["craft"] + ([] if abl_no_refine else ["refine"]) + ([] if abl_no_recomb else ["recombine"]))
        user = (f"Iteration {it}/{iterations}. Budget used {spent}/{budget}.{hint_txt}\n"
                f"Your best designs + their structure so far:\n{json.dumps(ctx)[:1400]}{recent_txt}{stall_txt}\n"
                f"State ONE hypothesis and ONE action ({_acts}).")
        try:
            reply = llm.chat([{"role": "system", "content": system_iter}, {"role": "user", "content": user}])
        except RuntimeError as exc:
            log({"iter": it, "error": "llm_failed", "detail": str(exc)[:150]}); break
        plan = extract_json(reply) or {}
        hyp = (plan.get("hypothesis") or "(no hypothesis)")[:300]
        act = plan.get("action") or {}
        if isinstance(act, str):      # some LLMs return action as a bare string, not {"type": ...}
            act = {"type": act}
        elif not isinstance(act, dict):
            act = {}
        atype = act.get("type", "craft")
        # Design A (noescape): latch on the first archive stall, then FORCE continued exploitation of the
        # incumbent basin (refine elite 0) instead of allowing an escape craft/recombine. The LLM is still
        # queried (hypothesis logged, iso-token) but its action is overridden so the search cannot escape.
        if abl_noescape and (escape_locked or stall >= 2):
            escape_locked = True
            atype = "refine"; act = {"type": "refine", "elite": 0}
        before = best["score"]

        cand = None
        if atype == "refine" and not abl_no_refine:
            i = int(act.get("elite", 0) or 0); arc = tools.archive
            cand = list(arc[i]["rule_sequence"]) if (arc and 0 <= i < len(arc)) else \
                   (list(best["rule_sequence"]) if best["rule_sequence"] else None)
        elif atype == "recombine" and not abl_no_recomb:
            arc = tools.archive; ia = int(act.get("elite_a", 0) or 0); ib = int(act.get("elite_b", 1) or 1)
            if arc and 0 <= ia < len(arc) and 0 <= ib < len(arc):
                kids = tools.neighbors(list(arc[ia]["rule_sequence"]), 1, rng, [arc[ib]["rule_sequence"]])
                cand = kids[0] if kids else list(arc[ia]["rule_sequence"])
        else:
            # craft, OR an ablated refine/recombine falling back to craft (guard only; the menu removed the
            # action so the LLM should not pick it). Use any rule_sequence it supplied, else no candidate.
            seq = [int(x) for x in (act.get("rule_sequence") or [])]
            cand = seq or None
        # split the remaining budget evenly across remaining iterations -> consistent iteration count
        iter_budget = max(neighbors, (budget - spent) // max(1, iterations - it + 1))
        ce = do_eval(cand) if cand else None
        cand_reward = ce.get("score") if ce else None

        # Deepen the GLOBAL best (compounding exploitation). do_eval() already promotes a better candidate
        # to 'best', so a winning craft/recombine is automatically what gets exploited next; the stall
        # signal keeps the agent's PROPOSALS diverse so a stuck basin eventually gets a fresh challenger.
        # If a promising candidate (within a margin of best) opens a DIFFERENT basin, explore it instead.
        search_seed = best["rule_sequence"] if best["rule_sequence"] else cand
        if (cand and cand_reward is not None and best["score"] is not None
                and list(cand) != list(search_seed or []) and cand_reward >= best["score"] - 0.2):
            search_seed = cand  # promising alternative basin -> explore it this iteration
        # CRITICAL: the automatic deep local search IS the "free" refine. When 'refine' is ablated it must be
        # disabled entirely, otherwise refine still happens every iteration and the ablation is invalid.
        ls_best = None; ls_hist = []
        if search_seed and not abl_no_refine:
            # Design A: once locked, the auto local search runs WITHOUT graft -> confined to one basin.
            ls_best, _seq, ls_hist = deep_local_search(
                search_seed, iter_budget, allow_graft=not (abl_noescape and escape_locked))

        improved = before is None or (best["score"] is not None and best["score"] > before + 1e-9)
        stall = 0 if improved else stall + 1
        recent_hyps.append(hyp[:70])
        entry = {"iter": it, "hypothesis": hyp, "action": atype,
                 "candidate_reward": round(cand_reward, 4) if cand_reward is not None else None,
                 "ls_round_scores": ls_hist, "stall": stall, "escape_locked": bool(abl_noescape and escape_locked),
                 "best_before": round(before, 4) if before is not None else None,
                 "best_after": round(best["score"], 4) if best["score"] is not None else None,
                 "improved": bool(improved), "spent": spent}
        reports.append(entry)
        log({"phase": "iteration", **entry})

    try:
        json.dump(reports, open(os.path.join(os.path.dirname(logf.name), "iterations.json"), "w"), indent=1)
    except Exception:
        pass
    # End-of-run agent retrospective (opt-in: one extra LLM call). Off by default so a run's token budget
    # stays exactly ~1 call/iteration; enable with AGENTX_FINAL_SUMMARY=1.
    evo = ""
    if os.environ.get("AGENTX_FINAL_SUMMARY"):
        evo = evolution_summary(llm, reports, spent, llm.prompt_tokens + llm.completion_tokens,
                                llm.n_calls, getattr(tools, "task_name", ""))
        if evo:
            log({"phase": "evolution_summary", "text": evo})
    return {"best": best, "evaluations_spent": spent, "steps": len(reports),
            "iterations_report": reports, "tool_counts": {"iterations": len(reports)},
            "evolution_summary": evo, "archive": tools.get_best(10)}


NAIVE_SYSTEM = """You are a robot-morphology designer for RoboGrammar. Given the grammar and the
best designs so far, output ONE new rule sequence (JSON list of 0-based ints starting at rule 0)
forming a COMPLETE legal robot that maximizes forward locomotion reward. Vary the topology from
the examples. Respond with ONLY: {"reasoning":"<short>","rule_sequence":[...]}"""


def run_naive(*, tools: DesignTools, llm: LLMClient, budget: int, logf,
              force_real_evals: bool = False) -> Dict[str, Any]:
    """RoboMorph-style baseline: each evaluation is ONE full LLM call that re-sends the ENTIRE
    grammar + few-shot elite context every time (no tools, no cheap pre-checks, no memory reuse).
    This is the 'pure LLM' the tool-based agent is compared against for token efficiency."""
    grammar_card = json.dumps(tools.inspect_grammar())  # re-sent on EVERY call (the waste)
    best = {"score": None, "rule_sequence": None}
    spent = 0

    def log(o):
        logf.write(json.dumps(o) + "\n"); logf.flush()

    while spent < budget:
        fewshot = tools.get_best(3)
        user = (f"Grammar:\n{grammar_card}\n\nBest designs so far:\n{json.dumps(fewshot)}\n\n"
                f"Task: {tools.task_name}. Output ONE new rule_sequence as JSON.")
        reply = llm.chat([{"role": "system", "content": NAIVE_SYSTEM},
                          {"role": "user", "content": user}])
        action = extract_json(reply)
        seq = [int(x) for x in (action or {}).get("rule_sequence", [])] if action else []
        if not seq:
            spent += 1
            log({"eval": spent, "error": "no_sequence", "best": best["score"],
                 "tokens": llm.prompt_tokens + llm.completion_tokens})
            continue
        # RoboMorph compiles/legalizes too; mirror that with one repair (a fair, legal design)
        rep = tools.repair(seq)
        final = rep.get("repaired_sequence") or seq
        if force_real_evals:
            tools.eval_cache.pop(tuple(final), None)
        obs = tools.evaluate(final)
        spent += 1
        sc = obs.get("score")
        if sc is not None and (best["score"] is None or sc > best["score"]):
            best = {"score": sc, "rule_sequence": final, "reward": obs.get("reward")}
        log({"eval": spent, "reward": obs.get("reward"), "valid": obs.get("valid"),
             "best": best["score"], "cached": obs.get("cached"),
             "rule_sequence": final,
             "tokens": llm.prompt_tokens + llm.completion_tokens})
    return {"best": best, "evaluations_spent": spent, "steps": spent}


ROBOMORPH_SYSTEM = """You are a robot-morphology designer for RoboGrammar. Using the grammar rules,
design ONE robot expressed as a rule_sequence (a JSON list of 0-based integer rule indices starting at
rule 0) that forms a COMPLETE legal robot maximizing forward-locomotion reward. You are shown the best
designs found so far as examples; propose a NEW design that improves on them. Respond with ONLY a JSON
object: {"reasoning":"<short>","rule_sequence":[...]}."""


def run_robomorph(*, tools: DesignTools, llm: LLMClient, budget: int, population: int,
                  top_k: int = 3, logf=None) -> Dict[str, Any]:
    """Faithful port of RoboMorph's LLM-guided GENERATIONAL evolution (Qiu et al. 2024) onto the
    RoboGrammar design language + our MPC evaluator, so it is directly comparable to every other method
    on our reward scale. Each generation FREEZES a top-k elite few-shot context, then makes `population`
    INDEPENDENT LLM calls (each conditioned on that same frozen context) to regenerate the whole
    population; the elite pool then updates for the next generation. Faithful to RoboMorph, there is NO
    grammar local search, NO value gate, and NO dedup -- every proposed design is a REAL MPC evaluation
    (duplicates are re-evaluated exactly as RoboMorph re-trains repeated designs), so the budget is spent
    on generated designs rather than on distinct ones. This is our RoboMorph-STYLE baseline."""
    grammar_card = json.dumps(tools.inspect_grammar())
    best = {"score": None, "rule_sequence": None}
    spent = 0
    gen = 0

    def log(o):
        logf.write(json.dumps(o) + "\n"); logf.flush()

    while spent < budget:
        gen += 1
        fewshot = tools.get_best(top_k)          # FROZEN for this whole generation (RoboMorph updates top-k only between generations)
        gen_evaluated = 0
        for _ in range(population):
            if spent >= budget:
                break
            user = (f"Grammar:\n{grammar_card}\n\nBest designs so far (top-{top_k}):\n"
                    f"{json.dumps(fewshot)}\n\nTask: {tools.task_name}. Design ONE NEW robot that "
                    f"improves on these. Output JSON {{\"reasoning\":\"...\",\"rule_sequence\":[...]}}.")
            reply = llm.chat([{"role": "system", "content": ROBOMORPH_SYSTEM},
                              {"role": "user", "content": user}])
            action = extract_json(reply)
            seq = [int(x) for x in (action or {}).get("rule_sequence", [])] if action else []
            if not seq:
                spent += 1
                log({"gen": gen, "eval": spent, "error": "no_sequence", "best": best["score"],
                     "tokens": llm.prompt_tokens + llm.completion_tokens})
                continue
            rep = tools.repair(seq)               # RoboMorph compiles/legalizes too; one repair = a fair legal design
            final = rep.get("repaired_sequence") or seq
            tools.eval_cache.pop(tuple(final), None)   # NO dedup: every design is a real MPC eval
            obs = tools.evaluate(final)
            spent += 1
            gen_evaluated += 1
            sc = obs.get("score")
            if sc is not None and (best["score"] is None or sc > best["score"]):
                best = {"score": sc, "rule_sequence": final, "reward": obs.get("reward")}
            log({"gen": gen, "eval": spent, "reward": obs.get("reward"), "valid": obs.get("valid"),
                 "best": best["score"], "rule_sequence": final,
                 "tokens": llm.prompt_tokens + llm.completion_tokens})
        log({"gen": gen, "generation_done": True, "evaluated": gen_evaluated, "spent": spent,
             "best": best["score"]})
    return {"best": best, "evaluations_spent": spent, "steps": gen}


BATCH_SYSTEM = """You are a robot-morphology designer for RoboGrammar. Propose DIVERSE rule
sequences (each a JSON list of 0-based ints starting at rule 0) forming COMPLETE legal robots
that maximize forward locomotion reward. Given the best designs so far, output a JSON object:
{"designs":[{"reasoning":"<short>","rule_sequence":[...]}, ...]}. Make the topologies genuinely
DIFFERENT from each other and from the examples (vary limb count, joints, branching)."""


def run_efficient(*, tools: DesignTools, llm: LLMClient, budget: int, batch_k: int,
                  logf, surrogate: bool = False) -> Dict[str, Any]:
    """Token-efficient agent: ONE LLM call proposes K candidates; the agent then validates and
    repairs them LOCALLY (0 LLM tokens) and evaluates only the legal, novel ones; the batch's
    rewards feed the next call. This amortizes the grammar/context cost over K designs and pushes
    all trial-and-error into free local tools — the intended 'agent beats pure LLM' design."""
    grammar_card = json.dumps(tools.inspect_grammar())
    best = {"score": None, "rule_sequence": None}
    spent = 0
    rnd = 0

    def log(o):
        logf.write(json.dumps(o) + "\n"); logf.flush()

    while spent < budget:
        rnd += 1
        if surrogate:  # verbal credit assignment over the reward<->structure history
            ctx = json.dumps(tools.archive_feature_summary(8))
            sys_prompt, hdr = SURROGATE_SYSTEM, "Evaluated designs (reward vs structure)"
        else:
            ctx = json.dumps(tools.get_best(3))
            sys_prompt, hdr = BATCH_SYSTEM, "Best designs so far"
        user = (f"Grammar:\n{grammar_card}\n\n{hdr}:\n{ctx}\n\n"
                f"Propose {batch_k} DIVERSE higher-reward designs as JSON {{\"designs\":[...]}}.")
        reply = llm.chat([{"role": "system", "content": sys_prompt},
                          {"role": "user", "content": user}])
        obj = extract_json(reply) or {}
        designs = obj.get("designs") or []
        evaluated = 0
        for d in designs:
            if spent >= budget:
                break
            seq = [int(x) for x in (d.get("rule_sequence") or [])] if isinstance(d, dict) else []
            if not seq:
                continue
            # LOCAL validate + repair (zero LLM tokens) — the agent's cheap trial-and-error
            if not tools.validate(seq).get("valid"):
                seq = tools.repair(seq).get("repaired_sequence") or seq
            obs = tools.evaluate(seq)  # eval_cache dedups
            if obs.get("cached"):
                continue  # memory: don't spend budget re-evaluating a known design
            spent += 1
            evaluated += 1
            sc = obs.get("score")
            if sc is not None and (best["score"] is None or sc > best["score"]):
                best = {"score": sc, "rule_sequence": seq, "reward": obs.get("reward")}
        log({"round": rnd, "proposed": len(designs), "evaluated": evaluated,
             "best": best["score"], "tokens": llm.prompt_tokens + llm.completion_tokens})
    return {"best": best, "evaluations_spent": spent, "steps": rnd}


SURROGATE_SYSTEM = """You are a robot-morphology design strategist for RoboGrammar. You are shown
EVALUATED designs with their reward AND structural features (link count, node count, self-collision,
rule sequence). FIRST reason about which structural features drive higher reward (verbal credit
assignment). THEN propose DIVERSE rule sequences (JSON lists of 0-based ints starting at rule 0)
that break OUT of the current local optimum toward higher reward. Respond with ONLY a JSON object:
{"analysis":"<which features help/hurt>","designs":[{"reasoning":"<short>","rule_sequence":[...]}, ...]}"""


def _legalize(tools: DesignTools, d: Any) -> Optional[List[int]]:
    """Parse an LLM design dict into a legal rule sequence (local validate, else repair)."""
    seq = [int(x) for x in (d.get("rule_sequence") or [])] if isinstance(d, dict) else []
    if not seq:
        return None
    if not tools.validate(seq).get("valid"):
        seq = tools.repair(seq).get("repaired_sequence") or seq
    return seq or None


def run_memetic(*, tools: DesignTools, llm: LLMClient, budget: int, batch_k: int,
                neighbors: int, elites: int, explore_seed: int, reseed_patience: int,
                min_gain: float, llm_every: int = 0, explore_burst: int = 0,
                restart_patience: int = 2, auto_restart: bool = False,
                restart_free_tries: int = 1, logf=None) -> Dict[str, Any]:
    """Memetic agent: the LLM does EXPLORATION (diverse seeds + stall-escapes) while a grammar-aware
    LOCAL SEARCH does EXPLOITATION (mutate the elites -> evaluate neighbors, 0 LLM tokens). When local
    search stalls, the LLM is re-invoked with reward-vs-structure feedback (a 'verbal surrogate') to
    escape the local optimum. Tokens go only to creative jumps; most of the eval budget is free local
    moves -- the mechanism meant to CLIMB past what pure batch-proposal (efficient mode) plateaus at."""
    rng = random.Random(explore_seed)
    grammar_card = json.dumps(tools.inspect_grammar())
    best = {"score": None, "rule_sequence": None}
    spent = 0
    rnd = 0
    traj: List[Dict[str, Any]] = []

    def log(o):
        logf.write(json.dumps(o) + "\n"); logf.flush()

    def do_eval(seq, source):
        nonlocal spent, best
        if not seq:
            return None, False
        obs = tools.evaluate(seq)
        if obs.get("cached"):
            return obs, False
        spent += 1
        sc = obs.get("score")
        improved = sc is not None and (best["score"] is None or sc > best["score"])
        if improved:
            best = {"score": sc, "rule_sequence": list(seq), "reward": obs.get("reward")}
            try:  # persist best on every improvement so a killed run never loses its design
                with open(os.path.join(os.path.dirname(logf.name), "best_live.json"), "w") as bf:
                    json.dump({"score": sc, "reward": obs.get("reward"),
                               "rule_sequence": list(seq), "eval": spent, "source": source}, bf)
            except Exception:
                pass
        traj.append({"eval": spent, "best": best["score"], "this": sc, "source": source})
        return obs, improved

    # ---- CONTINUE-EXPLORE: resume from a prior run's checkpoint (memory + best), not from scratch ----
    n_resume = tools.load_checkpoint(tools.resume_path) if tools.resume_path else 0
    if n_resume and tools.archive:
        e0 = tools.archive[0]
        best = {"score": e0.get("actual_score"), "rule_sequence": e0.get("rule_sequence"),
                "reward": e0.get("actual_reward")}
        log({"phase": "resume", "restored_elites": n_resume, "cached": len(tools.eval_cache),
             "best": best["score"]})

    # ---- WARM START (cross-run memory): preload the archive with the best past designs ----
    n_warm = tools.warm_start()
    if n_warm and tools.archive:
        e0 = tools.archive[0]
        best = {"score": e0.get("actual_score"), "rule_sequence": e0.get("rule_sequence"),
                "reward": e0.get("actual_reward")}
        log({"phase": "warmstart", "added": n_warm, "best": best["score"]})

    # ---- SEED (exploration): one LLM batch proposal + a few free random rollouts ----
    _hint = tools.vlm_terrain_hint()
    _hint_txt = (f"\nVLM terrain analysis (a vision model examined this terrain's side profile): "
                 f"{_hint}\n" if _hint else "")
    user = (f"Grammar:\n{grammar_card}\n{_hint_txt}\nTask: {tools.task_name}. "
            f"Propose {batch_k} DIVERSE designs as JSON {{\"designs\":[...]}}.")
    reply = llm.chat([{"role": "system", "content": BATCH_SYSTEM},
                      {"role": "user", "content": user}])
    seed_designs = (extract_json(reply) or {}).get("designs") or []
    for d in seed_designs:
        if spent >= budget:
            break
        do_eval(_legalize(tools, d), "llm_seed")
    if "randomseed" not in tools.ablate:
        for _ in range(batch_k):
            if spent >= budget:
                break
            seq = tools.random_complete([0], rng)
            if seq and tools.validate(seq).get("valid"):
                do_eval(seq, "random_seed")
    log({"phase": "seed", "spent": spent, "best": best["score"], "llm_designs": len(seed_designs),
         "archive": len(tools.archive), "tokens": llm.prompt_tokens + llm.completion_tokens})

    # ---- MEMETIC LOOP: exploit (local search) + escape (verbal surrogate) + multi-start restart ----
    stall = 0
    no_progress = 0
    basin_ref = best["score"] if best["score"] is not None else -1e9  # global-best at last restart
    basin_stall = 0                 # consecutive rounds the GLOBAL best did not move (escape can't reset this)
    n_basins = 1
    basin_bests: List[float] = []   # best reward of each exhausted basin (evidence the run sampled K basins)
    free_restarts = 0               # consecutive FREE basin restarts since the last paid LLM reseed (auto-restart)
    while spent < budget:
        rnd += 1
        spent_before = spent
        best_before = best["score"] if best["score"] is not None else -1e9
        top = [e["rule_sequence"] for e in tools.archive[:elites]]
        if "localsearch" in tools.ablate:
            # ablation: no local search -> LLM proposes a fresh batch each round (efficient-style)
            user = (f"Grammar:\n{grammar_card}\n\nBest designs so far:\n{json.dumps(tools.get_best(3))}\n\n"
                    f"Propose {batch_k} DIVERSE higher-reward designs as JSON {{\"designs\":[...]}}.")
            reply = llm.chat([{"role": "system", "content": BATCH_SYSTEM},
                              {"role": "user", "content": user}])
            for d in (extract_json(reply) or {}).get("designs", []):
                if spent >= budget:
                    break
                do_eval(_legalize(tools, d), "llm_round")
        else:
            for parent in top:
                if spent >= budget:
                    break
                for child in tools.neighbors(parent, neighbors, rng, donors=top):
                    if spent >= budget:
                        break
                    do_eval(child, "mutate")
        cur = best["score"] if best["score"] is not None else -1e9
        round_gain = cur - best_before
        # escape on DIMINISHING returns, not just zero gain: a round that improves the
        # best by < min_gain counts as a stall -> trigger an LLM global jump
        stall = 0 if round_gain >= min_gain else stall + 1
        log({"round": rnd, "phase": "exploit", "spent": spent, "best": best["score"],
             "round_gain": round(round_gain, 4), "stall": stall,
             "tokens": llm.prompt_tokens + llm.completion_tokens})

        # under --auto-restart the FREE burst is the PRIMARY stall response (size batch_k), replacing
        # the paid per-stall LLM escape; otherwise it only fires when --explore-burst K>0.
        burst_n = max(explore_burst, batch_k) if auto_restart else explore_burst
        if stall >= reseed_patience and spent < budget and burst_n > 0:
            # free EXPLORATION burst: inject structurally-distant designs to escape a converged basin
            for seq in tools.diversity_burst(burst_n, rng):
                if spent >= budget:
                    break
                do_eval(seq, "novelty")
            if auto_restart:
                stall = 0  # the free burst IS the stall response; reset like the (suppressed) LLM escape
            log({"round": rnd, "phase": "explore_burst", "spent": spent, "best": best["score"]})

        if (not auto_restart) and stall >= reseed_patience and spent < budget and "escape" not in tools.ablate:
            feats = tools.archive_feature_summary(8)
            user = (f"Grammar:\n{grammar_card}\n\nEvaluated designs (reward vs structure):\n"
                    f"{json.dumps(feats)}\n\nLocal search is stuck at best reward {best['score']}. "
                    f"Identify which structural features drive reward, then propose {batch_k} "
                    f"GENUINELY NEW designs to escape this local optimum.")
            reply = llm.chat([{"role": "system", "content": SURROGATE_SYSTEM},
                              {"role": "user", "content": user}])
            obj = extract_json(reply) or {}
            for d in obj.get("designs", []):
                if spent >= budget:
                    break
                do_eval(_legalize(tools, d), "llm_escape")
            stall = 0
            log({"round": rnd, "phase": "escape", "spent": spent, "best": best["score"],
                 "analysis": (obj.get("analysis") or "")[:200],
                 "tokens": llm.prompt_tokens + llm.completion_tokens})

        # periodic global injection: fresh DIVERSE LLM proposals every llm_every rounds, which
        # local search then refines -- the hybrid that combines efficient's reach with cheap exploit
        if llm_every and rnd % llm_every == 0 and spent < budget:
            user = (f"Grammar:\n{grammar_card}\n\nBest designs so far:\n"
                    f"{json.dumps(tools.get_best(3))}\n\nPropose {batch_k} DIVERSE higher-reward "
                    f"designs as JSON {{\"designs\":[...]}}.")
            reply = llm.chat([{"role": "system", "content": BATCH_SYSTEM},
                              {"role": "user", "content": user}])
            for d in (extract_json(reply) or {}).get("designs", []):
                if spent >= budget:
                    break
                do_eval(_legalize(tools, d), "llm_inject")
            log({"round": rnd, "phase": "inject", "spent": spent, "best": best["score"],
                 "tokens": llm.prompt_tokens + llm.completion_tokens})

        # ---- MULTI-START ITERATED LOCAL SEARCH: when the GLOBAL best stops moving (this basin is
        # exhausted -- burst + escape already failed to recover), HARD-RESTART into a fresh distant
        # basin. The global hall-of-fame `best` and the eval_cache are KEPT (no re-simulation); only
        # the WORKING archive is dropped so local search abandons the dead basin. This is the honest,
        # cold-start way to get best-of-K reliability inside ONE run: a single invocation samples
        # several basins, so its FLOOR rises instead of being pinned to one unlucky seed's basin. ----
        cur_global = best["score"] if best["score"] is not None else -1e9
        if cur_global > basin_ref + 1e-9:
            basin_ref = cur_global
            basin_stall = 0
        else:
            basin_stall += 1
        if restart_patience and basin_stall >= restart_patience and spent < budget:
            basin_bests.append(round(cur_global, 3) if best["score"] is not None else None)
            n_basins += 1
            # --auto-restart ESCALATION: the first `restart_free_tries` dead-basin restarts reseed the
            # next basin with FREE tools (novelty-filtered random rollouts) -> 0 LLM tokens. Only when
            # free restarts keep failing to move the global best do we pay for ONE LLM reseed. This keeps
            # a single cold run token-frugal while still sampling several basins (best-of-K reliability).
            use_llm = (not auto_restart) or (free_restarts >= restart_free_tries)
            if use_llm:
                tried_feats = tools.archive_feature_summary(6)  # capture BEFORE clearing the working archive
                tools.archive = []  # abandon the exhausted basin's elites; eval_cache + global best are kept
                user = (f"Grammar:\n{grammar_card}\n{_hint_txt}\nTask: {tools.task_name}. "
                        f"Restart #{n_basins}: the search exhausted one design family (best reward "
                        f"{round(cur_global, 3)}). Propose {batch_k} designs that are STRUCTURALLY "
                        f"DIFFERENT from these already-explored ones:\n{json.dumps(tried_feats)}\n"
                        f"Use different limb counts / topologies. JSON {{\"designs\":[...]}}.")
                reply = llm.chat([{"role": "system", "content": BATCH_SYSTEM},
                                  {"role": "user", "content": user}])
                n_seed = 0
                for d in (extract_json(reply) or {}).get("designs", []):
                    if spent >= budget:
                        break
                    if do_eval(_legalize(tools, d), "restart_seed")[0] is not None:
                        n_seed += 1
                free_restarts = 0
                phase = "restart_llm"
            else:
                # FREE restart: novelty-filtered rollouts distant from the exhausted elites (captured
                # BEFORE clearing the working archive), no LLM call.
                burst = tools.diversity_burst(batch_k, rng)
                tools.archive = []
                n_seed = 0
                for seq in burst:
                    if spent >= budget:
                        break
                    if do_eval(seq, "restart_free")[0] is not None:
                        n_seed += 1
                free_restarts += 1
                phase = "restart_free"
            if "randomseed" not in tools.ablate:  # also FREE random rollouts to seed a distant basin
                for _ in range(batch_k):
                    if spent >= budget:
                        break
                    seq = tools.random_complete([0], rng)
                    if seq and tools.validate(seq).get("valid"):
                        do_eval(seq, "restart_random")
            basin_stall = 0
            stall = 0
            basin_ref = best["score"] if best["score"] is not None else -1e9
            log({"round": rnd, "phase": phase, "basin": n_basins, "spent": spent,
                 "best": best["score"], "seeded": n_seed, "free_restarts": free_restarts,
                 "tokens": llm.prompt_tokens + llm.completion_tokens})

        # safety: if a full round produced no new evaluations, don't spin forever
        if spent == spent_before:
            no_progress += 1
            if no_progress >= 3:
                log({"round": rnd, "phase": "halt_no_candidates", "spent": spent})
                break
        else:
            no_progress = 0

    tools.save_checkpoint(os.path.join(os.path.dirname(logf.name), "checkpoint.json"))
    # global top-K rebuilt from the eval cache (hard restarts clear the working archive each basin,
    # so tools.get_best() only sees the last basin -- this spans ALL basins)
    scored = [(list(k), v) for k, v in tools.eval_cache.items() if v.get("score") is not None]
    scored.sort(key=lambda kv: kv[1]["score"], reverse=True)
    global_top = [{"rule_sequence": k, "score": v["score"], "reward": v.get("reward"),
                   "metrics": v.get("metrics")} for k, v in scored[:10]]
    return {"best": best, "evaluations_spent": spent, "steps": rnd,
            "trajectory": traj, "archive": {"count": len(tools.eval_cache), "best": global_top},
            "basins": {"n": n_basins, "exhausted_bests": basin_bests}}


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Tool-based ReAct DesignAgent for RoboGrammar.")
    p.add_argument("--task", default="FlatTerrainTask")
    p.add_argument("--grammar-file", default="/app/data/designs/grammar_apr30.dot")
    p.add_argument("--repo-root", default="/app")
    p.add_argument("--budget", type=int, default=500, help="number of MPC evaluations allowed")
    p.add_argument("--max-steps", type=int, default=80, help="hard cap on agent turns")
    p.add_argument("--max-rule-seq-len", type=int, default=25)
    p.add_argument("--mpc-procs", type=int, default=4)
    p.add_argument("--opt-seed", type=int, default=0)
    p.add_argument("--no-noise", action="store_true")
    p.add_argument("--score-mode", default="reward", choices=["reward", "fitness"])
    p.add_argument("--llm-base-url", default=os.environ.get("QWEN_URL", "http://127.0.0.1:8000/v1"))
    p.add_argument("--model", default=os.environ.get("QWEN_MODEL", "qwen3-vl-32b"))
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--max-tokens", type=int, default=1536,
                   help="LLM completion cap; must be large enough that batch proposals (K designs) "
                        "do not truncate into unparseable JSON")
    p.add_argument("--run-name", default="design_agent")
    p.add_argument("--output-root",
                   default=os.path.join(
                       os.environ.get("DESIGNBENCH_ROOT",
                                      os.path.dirname(os.path.abspath(__file__))),
                       "design_agent_runs"),
                   help="where run directories are written (default: $DESIGNBENCH_ROOT/design_agent_runs, "
                        "falling back to the directory holding this file)")
    p.add_argument("--iterations", type=int, default=100,
                   help="agentx: fixed number of hypothesis->test->refine iterations (0=auto from budget). "
                        "Consistent exploration rounds, never too few.")
    p.add_argument("--ls-rounds", type=int, default=5,
                   help="agentx: local-search hill-climb rounds per iteration (depth of exploitation)")
    p.add_argument("--mode", default="designagent",
                   choices=["designagent", "robomorph-style",
                            "agentx", "naive", "agent", "efficient", "memetic", "robomorph"],
                   help="'designagent' (= 'agentx') is DesignAgent; 'robomorph-style' (= 'naive') is the "
                        "RoboMorph-style re-prompting baseline. Other modes: 'agent'=ReAct; "
                        "'efficient'=batch+local-filter; 'memetic'=batch seeds+local search+verbal surrogate; "
                        "'robomorph'=faithful RoboMorph generational evolution (population + top-k elite few-shot, "
                        "no tools/dedup) on our grammar+MPC")
    p.add_argument("--batch-k", type=int, default=5, help="candidates per LLM call (efficient/memetic)")
    p.add_argument("--population", type=int, default=32,
                   help="robomorph mode: designs regenerated per generation (RoboMorph default 32)")
    p.add_argument("--surrogate", action="store_true",
                   help="efficient mode: feed reward<->structure history + credit-assignment prompt "
                        "(verbal surrogate) instead of just the top-3 few-shot")
    p.add_argument("--force-real-evals", action="store_true",
                   help="naive mode: disable eval-cache reuse before each repaired design evaluation, "
                        "so the budget counts real MPC calls even for repeated LLM outputs")
    p.add_argument("--neighbors", type=int, default=6, help="local-search neighbors per elite (memetic)")
    p.add_argument("--elites", type=int, default=4, help="elites refined by local search each round (memetic)")
    p.add_argument("--explore-seed", type=int, default=0, help="RNG seed for mutation operators (memetic)")
    p.add_argument("--llm-seed", type=int, default=None,
                   help="seed sent to the LLM sampler (vLLM) for reproducible proposals; pair with --explore-seed")
    p.add_argument("--llm-cache", default="",
                   help="dir to cache+replay LLM completions by prompt-hash -> bit-exact reproducible search "
                        "(re-run with same seeds replays offline, 0 network calls)")
    p.add_argument("--reseed-patience", type=int, default=1,
                   help="stalled exploit rounds before an LLM verbal-surrogate escape (memetic)")
    p.add_argument("--min-gain", type=float, default=0.05,
                   help="an exploit round improving best by < this counts as a stall (memetic); "
                        "drives the global<->local alternation")
    p.add_argument("--llm-every", type=int, default=0,
                   help="memetic: also inject a fresh DIVERSE LLM proposal batch every N exploit "
                        "rounds (0=off); hybrid of efficient's reach + local refinement")
    p.add_argument("--explore-burst", type=int, default=0,
                   help="exploration tool: on convergence/stall, inject K structurally-distant (novel) "
                        "designs to escape a repeated rule-sequence basin (0=off)")
    p.add_argument("--restart-patience", type=int, default=2,
                   help="multi-start ILS: HARD-RESTART into a fresh basin (drop working elites, keep "
                        "global best + eval cache) after the GLOBAL best stalls this many rounds (0=off). "
                        "Raises a single COLD run's floor by sampling several basins -- honest best-of-K.")
    p.add_argument("--auto-restart", action="store_true",
                   help="B / adaptive restart: escape stalls with FREE tools first (diversity_burst + "
                        "random rollouts), suppress the per-stall paid LLM escape, and pay for an LLM "
                        "reseed only after --restart-free-tries free restarts fail. Token-frugal multi-start ILS.")
    p.add_argument("--restart-free-tries", type=int, default=1,
                   help="under --auto-restart: consecutive FREE basin restarts before escalating to ONE "
                        "paid LLM reseed (higher = more frugal / fewer LLM calls)")
    p.add_argument("--ablate", default="",
                   help="comma list of tools/actions to DISABLE for ablation: "
                        "localsearch,graft,escape,randomseed,memory,vlm; agentx action-level: "
                        "refine (drops the refine action + the free auto local search), "
                        "recomb (drops the recombine action + graft), "
                        "stagnation (drops the archive-stagnation 'STUCK' signal from the state summary "
                        "Sigma -> policy is blind to when a basin is exhausted; menu unchanged), "
                        "noescape (Bounded-exploitation: latch on first stall, then force refine of the "
                        "incumbent + no cross-basin graft -> search is confined to a single basin, no "
                        "stagnation-triggered escape). craft is never ablated.")
    p.add_argument("--warm-start", type=int, default=0,
                   help="cross-run memory: preload K best PAST designs for this terrain as elites (0=off)")
    p.add_argument("--resume", default="",
                   help="continue-explore: resume from a prior run's checkpoint — a run name in "
                        "design_agent_runs/ or a path to checkpoint.json (restores archive + eval cache)")
    p.add_argument("--gate", default="off", choices=["off", "on"],
                   help="experience gate: score candidates with the value model in valuefn/ and skip "
                        "low-value ones before simulation (skipped designs are not charged)")
    p.add_argument("--gate-preset", default="default", choices=["default", "loose"],
                   help="gate settings: default = over 5, tau 4.0, margin 0.8, explore 0.25; "
                        "loose = over 6, tau 4.0, margin 1.5, explore 0.5")
    p.add_argument("--eval-log", default="",
                   help="append one JSON line per charged MPC evaluation to this file")
    args = p.parse_args(argv)
    args.mode = {"designagent": "agentx", "robomorph-style": "naive"}.get(args.mode, args.mode)
    if args.gate == "on":
        _over, _tau, _margin, _explore = {"default": ("5", "4.0", "0.8", "0.25"),
                                          "loose": ("6", "4.0", "1.5", "0.5")}[args.gate_preset]
        os.environ.update({"VALUE_GATE": "1", "VALUE_GATE_MODE": "threshold", "VALUE_GATE_OVER": _over,
                           "VALUE_GATE_TAU": _tau, "VALUE_GATE_MARGIN": _margin,
                           "VALUE_GATE_EXPLORE": _explore})
    if args.eval_log:
        os.environ["VALUEFN_LOG"] = os.path.abspath(args.eval_log)

    # reproducibility: pin every search-side RNG to explore_seed (LLM sampler -> --llm-seed; MPC -> --opt-seed).
    random.seed(args.explore_seed)
    try:
        import numpy as _np
        _np.random.seed(args.explore_seed & 0x7FFFFFFF)
    except Exception:
        pass

    out_dir = Path(args.output_root) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["ABL_RUN"] = args.run_name
    ablate = [x.strip() for x in args.ablate.split(",") if x.strip()]
    resume_path = ""
    if args.resume:
        _c = Path(args.resume)
        resume_path = str(_c) if _c.is_file() else str(Path(args.output_root) / args.resume / "checkpoint.json")
    tools = DesignTools(
        repo_root=Path(args.repo_root), grammar_file=args.grammar_file,
        task_name=args.task, score_mode=args.score_mode, mpc_procs=args.mpc_procs,
        opt_seed=args.opt_seed, no_noise=args.no_noise, max_rule_seq_len=args.max_rule_seq_len,
        ablate=ablate, warm_start_k=args.warm_start, resume_path=resume_path)
    llm = LLMClient(args.llm_base_url, args.model,
                    api_key=os.environ.get("LLM_API_KEY", "dummy"),  # real key for paid APIs (OpenRouter etc.); "dummy" for local vLLM
                    temperature=args.temperature,
                    max_tokens=args.max_tokens, seed=args.llm_seed,
                    cache_dir=(args.llm_cache or None))

    print(f"[design_agent] mode={args.mode} task={args.task} budget={args.budget} model={args.model}", flush=True)
    with open(out_dir / "trace.jsonl", "w") as logf:
        if args.mode == "naive":
            result = run_naive(tools=tools, llm=llm, budget=args.budget, logf=logf,
                               force_real_evals=args.force_real_evals)
        elif args.mode == "robomorph":
            result = run_robomorph(tools=tools, llm=llm, budget=args.budget,
                                   population=args.population, logf=logf)
        elif args.mode == "efficient":
            result = run_efficient(tools=tools, llm=llm, budget=args.budget,
                                   batch_k=args.batch_k, logf=logf, surrogate=args.surrogate)
        elif args.mode == "memetic":
            result = run_memetic(tools=tools, llm=llm, budget=args.budget, batch_k=args.batch_k,
                                 neighbors=args.neighbors, elites=args.elites,
                                 explore_seed=args.explore_seed,
                                 reseed_patience=args.reseed_patience,
                                 min_gain=args.min_gain, llm_every=args.llm_every,
                                 explore_burst=args.explore_burst,
                                 restart_patience=args.restart_patience,
                                 auto_restart=args.auto_restart,
                                 restart_free_tries=args.restart_free_tries, logf=logf)
        elif args.mode == "agentx":
            n_iter = args.iterations or max(10, args.budget // 25)  # consistent, never too few
            result = run_agent_iter(tools=tools, llm=llm, budget=args.budget, iterations=n_iter,
                                    ls_rounds=args.ls_rounds, neighbors=args.neighbors,
                                    explore_seed=args.explore_seed, logf=logf)
        else:
            result = run_agent(tools=tools, llm=llm, budget=args.budget,
                               max_steps=args.max_steps, explore_seed=args.explore_seed, logf=logf)
    result["mode"] = args.mode
    result["config"] = {"task": args.task, "mode": args.mode, "model": args.model,
                        "budget": args.budget, "explore_seed": args.explore_seed,
                        "llm_seed": args.llm_seed, "opt_seed": args.opt_seed,
                        "temperature": args.temperature, "ablate": ablate,
                        "warm_start": args.warm_start, "auto_restart": args.auto_restart,
                        "restart_free_tries": args.restart_free_tries, "restart_patience": args.restart_patience,
                        "batch_k": args.batch_k, "neighbors": args.neighbors, "elites": args.elites,
                        "reseed_patience": args.reseed_patience, "min_gain": args.min_gain}
    result["llm_tokens"] = {"prompt": llm.prompt_tokens, "completion": llm.completion_tokens,
                            "total": llm.prompt_tokens + llm.completion_tokens, "calls": llm.n_calls,
                            "cache_hits": llm.cache_hits, "cache_misses": llm.cache_misses}
    # value-gate accounting: designs the gate screened, and (threshold mode) how many were skipped for
    # FREE (predicted-low -> not simulated, not charged to the MPC budget). evaluations_spent = real MPC.
    result["value_gate"] = {"active": tools.gate is not None, "mode": getattr(tools, "gate_mode", None),
                            "screened": getattr(tools, "gate_screened", 0),
                            "skipped_free": getattr(tools, "gate_skipped", 0)}
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    if tools.gate is not None:
        vg = result["value_gate"]
        print(f"[design_agent] value-gate mode={vg['mode']} screened={vg['screened']} "
              f"skipped_free={vg['skipped_free']} (real MPC evals={result['evaluations_spent']})", flush=True)
    tot = result["llm_tokens"]["total"]
    ev = result["evaluations_spent"] or 1
    print(f"[design_agent] DONE mode={args.mode} best_score={result['best']['score']} "
          f"evals={result['evaluations_spent']} steps={result.get('steps')}", flush=True)
    print(f"[design_agent] LLM_tokens total={tot} calls={result['llm_tokens']['calls']} "
          f"tokens_per_eval={tot // ev}", flush=True)
    print(f"[design_agent] best_sequence={result['best']['rule_sequence']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
