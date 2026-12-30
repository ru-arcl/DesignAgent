#!/usr/bin/env python3
"""LLM-driven ReAct optimization loop for RoboGrammar."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib import error as urllib_error
from urllib import request as urllib_request


def load_private_env_file() -> None:
    """Load local key=value configuration without requiring extra dependencies."""
    candidate_paths: List[Path] = []

    custom_env_path = os.environ.get("LLM_OPTIMIZER_ENV_FILE")
    if custom_env_path:
        candidate_paths.append(Path(custom_env_path).expanduser())

    candidate_paths.append(Path.home() / ".config" / "designbench" / "llm_optimizer.env")

    for env_path in candidate_paths:
        if not env_path.exists():
            continue

        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("'").strip('"')
            if key:
                os.environ.setdefault(key, value)
        break


load_private_env_file()


DEFAULT_TASK = "FlatTerrainTask"
DEFAULT_GRAMMAR_FILE = "data/designs/grammar_apr30.dot"
DEFAULT_MAX_ITERATIONS = 20
DEFAULT_THRESHOLD = 0.0
DEFAULT_PREDICTOR_MODE = "off"
DEFAULT_SCORE_MODE = "reward"
DEFAULT_GRAMMAR_PROMPT_MODE = "full"
DEFAULT_MPC_PROCS = 4
DEFAULT_SIMULATION_TIMEOUT_SECONDS = 900
DEFAULT_LLM_TIMEOUT_SECONDS = 120
DEFAULT_JSON_RETRIES = 3
DEFAULT_HTTP_RETRIES = 5
DEFAULT_LLM_MIN_REQUEST_INTERVAL_SECONDS = 8.0
DEFAULT_LLM_RETRY_BASE_DELAY_SECONDS = 15.0
DEFAULT_LLM_RETRY_MAX_DELAY_SECONDS = 90.0
DEFAULT_LLM_THINKING_MODE = "disabled"
DEFAULT_DESIGNER_MAX_TOKENS = 160
DEFAULT_PREDICTOR_MAX_TOKENS = 32
DEFAULT_DESIGNER_HISTORY_MAX_MESSAGES = 10
DEFAULT_LLM_STOP_SEQUENCES: Sequence[str] = ("<|im_end|>", "</s>")
DEFAULT_SEARCH_MODE = "population"
DEFAULT_POPULATION_SIZE = 50
DEFAULT_ELITE_CONTEXT_K = 3
DEFAULT_DUPLICATE_SEQUENCE_WINDOW = 12
DEFAULT_LOCAL_COMPLETION_BEAM_WIDTH = 8
DEFAULT_LOCAL_COMPLETION_MAX_EXTRA_STEPS = 20
DEFAULT_LOCAL_COMPLETION_MAX_ACTIONS_PER_STATE = 8
DEFAULT_COLD_START_EXAMPLE_LIMIT = 2
ROBOMORPH_FORWARD_FITNESS_SCALE = 1000.0
FITNESS_MPC_BASE_VEL_WEIGHT = 8.0

DEFAULT_COLD_START_MOTIFS: Sequence[Dict[str, Any]] = (
    {
        "name": "balanced two-body crawler",
        "rule_names": (
            "make_robot",
            "make_body_with_legs",
            "append_limb_link",
            "make_long_limb_link",
            "end_limb",
            "append_body",
            "end_tail",
            "end_head",
            "make_normal_limb_link",
            "make_left_roll_limb_joint",
            "make_right_roll_limb_joint",
            "make_body_without_legs",
            "make_fixed_body_joint",
        ),
        "intent": "legged front body plus a simple rear body; useful legal scaffold, not a template to copy exactly",
    },
    {
        "name": "swing-lift limb variant",
        "rule_names": (
            "make_robot",
            "make_body_with_legs",
            "append_limb_link",
            "make_long_limb_link",
            "end_limb",
            "append_body",
            "end_tail",
            "end_head",
            "make_swing_limb_joint",
            "make_body_without_legs",
            "make_fixed_body_joint",
            "make_acute_lift_limb_joint",
        ),
        "intent": "same body scaffold, but explores a different limb actuation pattern",
    },
    {
        "name": "backward-lift limb variant",
        "rule_names": (
            "make_robot",
            "make_body_with_legs",
            "append_limb_link",
            "make_long_limb_link",
            "end_limb",
            "append_body",
            "end_tail",
            "end_head",
            "make_swing_limb_joint",
            "make_body_without_legs",
            "make_fixed_body_joint",
            "make_backwards_lift_limb_joint",
        ),
        "intent": "keeps the legal scaffold but changes limb lift direction for exploration",
    },
)


class LLMInterfaceError(RuntimeError):
    """Raised when the LLM interface cannot obtain a valid response."""


@dataclass
class DesignerProposal:
    reasoning: str
    rule_sequence: List[int]
    raw_response: str


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    return str(value)


def read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def summarize_grammar_text(grammar_text: str) -> str:
    rule_names = extract_rule_names(grammar_text)
    if not rule_names:
        condensed = " ".join(grammar_text.split())
        return condensed[:800]

    return f"Rule count: {len(rule_names)}. Rule indices and physical effects are listed in the semantics card below."


def normalize_grammar_prompt_mode(value: Any) -> str:
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"full", "compact"}:
            return lowered
    return DEFAULT_GRAMMAR_PROMPT_MODE


def build_grammar_prompt_section(grammar_text: str, grammar_prompt_mode: str) -> str:
    mode = normalize_grammar_prompt_mode(grammar_prompt_mode)
    if mode == "full":
        return (
            "Full RoboGrammar grammar specification:\n"
            f"{grammar_text.strip()}\n"
        )

    grammar_summary = summarize_grammar_text(grammar_text)
    return (
        "Compact grammar summary:\n"
        f"{grammar_summary}\n"
    )


def extract_rule_names(grammar_text: str) -> List[str]:
    return re.findall(r"^\s*digraph\s+([A-Za-z0-9_]+)\s*\{", grammar_text, flags=re.MULTILINE)


def humanize_rule_name(rule_name: str) -> str:
    return re.sub(r"[_\-]+", " ", rule_name).strip()


def describe_rule_effect(rule_name: str) -> str:
    normalized = rule_name.lower()
    readable = humanize_rule_name(rule_name)

    if normalized == "make_robot":
        return "start the morphology with a head-body-tail scaffold"
    if normalized == "append_body":
        return "extend the torso by inserting another body segment before the tail"
    if normalized == "make_body_with_legs":
        return "finalize a body link and attach mirrored limb terminals"
    if normalized == "make_body_without_legs":
        return "finalize a body link without appendages"
    if normalized == "append_limb_link":
        return "lengthen an open limb chain with one more limb link and joint"
    if normalized == "end_limb":
        return "close an open limb terminal"
    if normalized == "end_tail":
        return "close the tail terminal so the body chain can finish"
    if normalized == "end_head":
        return "close the head terminal so the front body can finish"
    if "long_limb_link" in normalized:
        return "choose a longer limb link, increasing reach and collision risk"
    if "normal_limb_link" in normalized:
        return "choose a normal limb link length for a compact appendage"
    if "fixed_body_joint" in normalized:
        return "make a rigid body-body connection for stability"
    if "roll_body_joint" in normalized:
        return "make a rolling hinge between body segments"
    if "swing_body_joint" in normalized:
        return "make a side-swing hinge between body segments"
    if "lift_body_joint" in normalized:
        return "make a vertical-lift hinge between body segments"
    if "left_roll_limb_joint" in normalized:
        return "orient one mirrored limb joint as a left roll hinge"
    if "right_roll_limb_joint" in normalized:
        return "orient one mirrored limb joint as a right roll hinge"
    if "swing_limb_joint" in normalized:
        return "make a limb swing hinge for fore-aft motion"
    if "acute_lift_limb_joint" in normalized:
        return "make a sharply angled limb lift hinge"
    if "obtuse_lift_limb_joint" in normalized:
        return "make a broad angled limb lift hinge"
    if "backwards_lift_limb_joint" in normalized:
        return "make a backward-oriented limb lift hinge"
    if "body" in normalized and "joint" in normalized:
        return "choose a body joint type"
    if "limb" in normalized and "joint" in normalized:
        return "choose a limb joint type"
    if "limb" in normalized and "link" in normalized:
        return "choose a limb link geometry"
    return f"apply the {readable} grammar action"


def build_rule_semantics_card(grammar_text: str) -> str:
    rule_names = extract_rule_names(grammar_text)
    if not rule_names:
        return ""

    lines = [
        "Rule semantics card:",
    ]
    for idx, rule_name in enumerate(rule_names):
        lines.append(f"- {idx}:{rule_name}: {describe_rule_effect(rule_name)}")
    return "\n".join(lines)


def build_score_objective_text(score_mode: str) -> str:
    selected_label = actual_score_label(score_mode)
    lines = [
        "Score objective:",
        f"- Optimize {selected_label}; higher is better.",
        "- actual_reward is the RoboGrammar MPC objective returned by simulation.",
        f"- actual_fitness is RoboMorph-style forward fitness: mean forward base velocity x {ROBOMORPH_FORWARD_FITNESS_SCALE:.0f}.",
    ]
    if score_mode == "fitness":
        lines.append(
            "- In fitness mode, MPC uses a forward-dominant stable objective before this scaled fitness is measured."
        )
    else:
        lines.append(
            "- Because reward is the MPC objective, prefer morphologies that combine forward progress with controllability and stable posture."
        )
    return "\n".join(lines)


def summarize_rule_sequence_motif(
    rule_sequence: Sequence[int],
    rule_names: Sequence[str],
) -> str:
    if not rule_sequence or not rule_names:
        return "no morphology summary available"

    counts = {
        "body_extensions": 0,
        "legged_bodies": 0,
        "plain_bodies": 0,
        "limb_extensions": 0,
        "closures": 0,
        "body_joint_choices": 0,
        "limb_joint_choices": 0,
        "limb_link_choices": 0,
    }
    readable_steps: List[str] = []
    for action in rule_sequence:
        if action < 0 or action >= len(rule_names):
            readable_steps.append(f"{action}:out_of_range")
            continue
        name = rule_names[action]
        lowered = name.lower()
        readable_steps.append(f"{action}:{name}")
        if lowered == "append_body":
            counts["body_extensions"] += 1
        elif lowered == "make_body_with_legs":
            counts["legged_bodies"] += 1
        elif lowered == "make_body_without_legs":
            counts["plain_bodies"] += 1
        elif lowered == "append_limb_link":
            counts["limb_extensions"] += 1
        elif lowered.startswith("end_"):
            counts["closures"] += 1
        elif "body_joint" in lowered:
            counts["body_joint_choices"] += 1
        elif "limb_joint" in lowered:
            counts["limb_joint_choices"] += 1
        elif "limb_link" in lowered:
            counts["limb_link_choices"] += 1

    compact_counts = {key: value for key, value in counts.items() if value}
    return (
        f"effects={json.dumps(compact_counts, ensure_ascii=True)}; "
        f"named_steps={', '.join(readable_steps[:10])}"
    )


def build_cold_start_examples_text(rule_names: Sequence[str]) -> str:
    if not rule_names:
        return ""

    name_to_index = {name: idx for idx, name in enumerate(rule_names)}
    examples: List[str] = []
    for motif in DEFAULT_COLD_START_MOTIFS:
        motif_rule_names = motif.get("rule_names") or ()
        if any(name not in name_to_index for name in motif_rule_names):
            continue
        sequence = [name_to_index[name] for name in motif_rule_names]
        examples.append(
            "\n".join(
                [
                    f"Example motif: {motif.get('name', 'legal motif')}",
                    f"Rule sequence: {json.dumps(sequence, ensure_ascii=True)}",
                    f"Design interpretation: {summarize_rule_sequence_motif(sequence, rule_names)}",
                    f"Use: {motif.get('intent', 'legal construction example')}.",
                ]
            )
        )
        if len(examples) >= DEFAULT_COLD_START_EXAMPLE_LIMIT:
            break

    if not examples:
        return ""

    return (
        "Cold-start legal construction motifs:\n"
        "These are examples of legal grammar construction patterns. Do not copy them exactly; mutate topology, joint choices, or limb lengths.\n"
        + "\n\n".join(examples)
    )


def build_design_heuristics_text(score_mode: str) -> str:
    selected_metric = score_name(score_mode)
    return (
        "Design heuristics:\n"
        "- Build a stable torso before spending many steps on limb details.\n"
        "- Balanced or mirrored limb motifs are often easier for MPC to control.\n"
        "- Longer limbs increase reach but also collision risk; pair limb length with joint orientation.\n"
        "- Close all head, tail, limb, body-link, and joint nonterminals before the max step budget.\n"
        f"- Optimize for {selected_metric}, but keep designs legal, terminal, and self-collision-free.\n"
        "- Avoid exact duplicates and tiny copies of elites unless the morphology changes meaningfully."
    )


def build_candidate_role_text(candidate_index: int, population_size: int) -> str:
    roles = [
        "exploit: make a nearby but meaningful mutation of the strongest elite motif",
        "topology expansion: add, remove, or reposition a body or limb segment while preserving validity",
        "joint variation: keep a useful scaffold but change body/limb joint choices",
        "limb geometry variation: change limb length or limb depth without leaving open terminals",
        "novelty: try a distinct legal scaffold, not just a tiny edit of the best design",
    ]
    role = roles[candidate_index % len(roles)]
    return f"{role} (candidate {candidate_index + 1} of {population_size})"


def build_feedback_diagnostics(robot_json_data: Optional[Dict[str, Any]]) -> str:
    if not robot_json_data:
        return ""

    diagnostic_keys = [
        "valid",
        "reason",
        "failed_step",
        "executed_rule_sequence",
        "available_actions_at_failure",
        "remaining_nonterminal_count",
        "completion_ratio",
        "legal_prefix_ratio",
        "self_collision",
        "graph_node_count",
        "graph_edge_count",
        "link_count",
        "joint_count",
    ]
    diagnostics = {
        key: robot_json_data.get(key)
        for key in diagnostic_keys
        if key in robot_json_data and robot_json_data.get(key) is not None
    }
    if not diagnostics:
        return ""
    return f"\nDiagnostics: {json.dumps(json_safe(diagnostics), ensure_ascii=True)}"


def discover_pyrobotdesign_paths(repo_root: Path) -> List[Path]:
    custom_dir = os.environ.get("PYROBOTDESIGN_BINDINGS_DIR")
    candidates: List[Path] = []
    if custom_dir:
        candidates.append(Path(custom_dir).expanduser())

    candidates.extend(
        [
            repo_root / "RoboGrammar" / "build" / "examples" / "python_bindings",
            repo_root / "GLSO" / "GLSO_RoboGrammar" / "build" / "examples" / "python_bindings",
            repo_root.parent / "GLSO" / "GLSO_RoboGrammar" / "build" / "examples" / "python_bindings",
            repo_root / "GLSO" / "GLSO_RoboGrammar" / "build_old_backup" / "examples" / "python_bindings",
            repo_root.parent / "GLSO" / "GLSO_RoboGrammar" / "build_old_backup" / "examples" / "python_bindings",
            repo_root / "RoboGrammar" / "examples" / "python_bindings",
        ]
    )

    discovered: List[Path] = []
    for path in candidates:
        if not path.exists():
            continue
        has_extension = any(path.glob("pyrobotdesign*.so")) or any(path.glob("pyrobotdesign*.pyd"))
        has_package = (path / "__init__.py").exists()
        if has_extension or has_package:
            discovered.append(path.resolve())

    deduped: List[Path] = []
    seen = set()
    for path in discovered:
        if path not in seen:
            deduped.append(path)
            seen.add(path)
    return deduped


def get_available_action_indices(
    rules: Sequence[Any],
    graph: Any,
    get_applicable_matches: Any,
) -> List[int]:
    available_actions: List[int] = []
    for idx, rule in enumerate(rules):
        if list(get_applicable_matches(rule, graph)):
            available_actions.append(idx)
    return available_actions


def resolve_repo_path(raw_path: str, repo_root: Path) -> Path:
    candidate = Path(raw_path).expanduser()
    candidates = []
    if candidate.is_absolute():
        candidates.append(candidate)
    else:
        candidates.extend(
            [
                repo_root / candidate,
                repo_root / "RoboGrammar" / candidate,
                repo_root / "RoboGrammar" / "data" / "designs" / candidate.name,
                repo_root / "RoboGrammar" / "examples" / "data" / "designs" / candidate.name,
            ]
        )

    for item in candidates:
        if item.exists():
            return item.resolve()

    return candidates[0].resolve() if candidates else candidate.resolve()


def strip_think_tags(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)


def extract_json_candidates(text: str) -> List[str]:
    cleaned = strip_think_tags(text).strip()
    candidates: List[str] = []

    if cleaned:
        candidates.append(cleaned)

    for pattern in (r"```json\s*(.*?)```", r"```\s*(.*?)```"):
        for match in re.finditer(pattern, cleaned, flags=re.DOTALL | re.IGNORECASE):
            snippet = match.group(1).strip()
            if snippet:
                candidates.append(snippet)

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(cleaned[start : end + 1].strip())

    deduped: List[str] = []
    seen = set()
    for candidate in candidates:
        if candidate not in seen:
            deduped.append(candidate)
            seen.add(candidate)
    return deduped


def parse_json_object(text: str) -> Dict[str, Any]:
    last_error: Optional[Exception] = None
    for candidate in extract_json_candidates(text):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc
            continue
        if not isinstance(parsed, dict):
            last_error = ValueError("Expected a JSON object.")
            continue
        return parsed
    raise ValueError(f"Could not parse a JSON object from model output: {last_error}")


def parse_strict_float(text: str) -> float:
    cleaned = strip_think_tags(text).strip()
    cleaned = cleaned.strip("`").strip()
    if cleaned.startswith('"') and cleaned.endswith('"'):
        cleaned = cleaned[1:-1].strip()

    float_pattern = r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$"
    if not re.fullmatch(float_pattern, cleaned):
        raise ValueError(f"Expected a bare float, got: {cleaned!r}")
    return float(cleaned)


def validate_rule_sequence(raw_sequence: Any) -> List[int]:
    if not isinstance(raw_sequence, list):
        raise ValueError("rule_sequence must be a JSON array.")
    if not raw_sequence:
        raise ValueError("rule_sequence must not be empty.")

    normalized: List[int] = []
    for index, item in enumerate(raw_sequence):
        if isinstance(item, bool):
            raise ValueError(f"rule_sequence[{index}] must be an integer, not a boolean.")
        if isinstance(item, int):
            normalized.append(item)
            continue
        if isinstance(item, float) and item.is_integer():
            normalized.append(int(item))
            continue
        if isinstance(item, str) and re.fullmatch(r"[+-]?\d+", item.strip()):
            normalized.append(int(item.strip()))
            continue
        raise ValueError(f"rule_sequence[{index}] must be an integer, got {item!r}.")

    return normalized


def make_rule_sequence_cache_key(rule_sequence: Sequence[int]) -> str:
    return json.dumps(list(rule_sequence), ensure_ascii=True, separators=(",", ":"))


def normalize_score_mode(value: Any) -> str:
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"reward", "fitness"}:
            return lowered
    return DEFAULT_SCORE_MODE


def score_name(score_mode: str) -> str:
    return "fitness" if normalize_score_mode(score_mode) == "fitness" else "reward"


def score_title(score_mode: str) -> str:
    return score_name(score_mode).title()


def actual_score_label(score_mode: str) -> str:
    return f"actual {score_name(score_mode)}"


def predicted_score_label(score_mode: str) -> str:
    return f"predicted {score_name(score_mode)}"


def get_mapping_score_mode(mapping: Optional[Dict[str, Any]]) -> str:
    if not isinstance(mapping, dict):
        return DEFAULT_SCORE_MODE
    direct = mapping.get("score_mode")
    if isinstance(direct, str):
        return normalize_score_mode(direct)
    config = mapping.get("config")
    if isinstance(config, dict):
        nested = config.get("score_mode")
        if isinstance(nested, str):
            return normalize_score_mode(nested)
    return DEFAULT_SCORE_MODE


def get_actual_score(mapping: Optional[Dict[str, Any]], *, fallback_mode: Optional[str] = None) -> Optional[float]:
    if not isinstance(mapping, dict):
        return None
    explicit_score = normalize_optional_float(mapping.get("actual_score"))
    if explicit_score is not None:
        return explicit_score
    best_explicit_score = normalize_optional_float(mapping.get("best_actual_score"))
    if best_explicit_score is not None:
        return best_explicit_score

    score_mode = normalize_score_mode(fallback_mode or get_mapping_score_mode(mapping))
    if score_mode == "fitness":
        return normalize_optional_float(mapping.get("actual_fitness", mapping.get("best_actual_fitness")))
    return normalize_optional_float(mapping.get("actual_reward", mapping.get("best_actual_reward")))


def get_predicted_score(mapping: Optional[Dict[str, Any]], *, fallback_mode: Optional[str] = None) -> Optional[float]:
    if not isinstance(mapping, dict):
        return None
    explicit_score = normalize_optional_float(mapping.get("predicted_score"))
    if explicit_score is not None:
        return explicit_score
    best_explicit_score = normalize_optional_float(mapping.get("best_predicted_score"))
    if best_explicit_score is not None:
        return best_explicit_score

    score_mode = normalize_score_mode(fallback_mode or get_mapping_score_mode(mapping))
    if score_mode == "reward":
        return normalize_optional_float(mapping.get("predicted_reward", mapping.get("best_predicted_reward")))
    return None


def load_predictor_cache_from_jsonl(
    jsonl_path: Path,
    *,
    score_mode: str = DEFAULT_SCORE_MODE,
) -> Dict[str, float]:
    cache: Dict[str, float] = {}
    if not jsonl_path.exists():
        return cache

    for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        rule_sequence = row.get("rule_sequence")
        row_mode = get_mapping_score_mode(row)
        if "score_mode" in row and row_mode != normalize_score_mode(score_mode):
            continue
        predicted_score = get_predicted_score(row, fallback_mode=score_mode)
        if isinstance(rule_sequence, list) and predicted_score is not None:
            cache[make_rule_sequence_cache_key(rule_sequence)] = predicted_score
    return cache


def normalize_optional_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        stripped = value.strip().lower()
        if stripped in {"", "none", "null", "-inf"}:
            return None
        return float(stripped)
    raise ValueError(f"Cannot normalize float value: {value!r}")


def compact_robot_json_data(robot_json_data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(robot_json_data, dict):
        return {}

    summary: Dict[str, Any] = {}
    for key in (
        "valid",
        "reason",
        "graph_node_count",
        "graph_edge_count",
        "remaining_nonterminal_count",
        "completion_ratio",
        "legal_prefix_ratio",
        "link_count",
        "joint_count",
        "self_collision",
        "structural_score",
    ):
        value = robot_json_data.get(key)
        if value is not None:
            summary[key] = json_safe(value)
    return summary


def elite_archive_sort_key(entry: Dict[str, Any]) -> Tuple[float, float, float, float]:
    actual_score = get_actual_score(entry)
    predicted_score = get_predicted_score(entry)
    structural_score = normalize_optional_float(entry.get("structural_score"))
    rule_sequence = entry.get("rule_sequence") or []
    return (
        actual_score if actual_score is not None else float("-inf"),
        predicted_score if predicted_score is not None else float("-inf"),
        structural_score if structural_score is not None else float("-inf"),
        -float(len(rule_sequence)),
    )


def build_best_design_prompt_entry(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    robot_json_data = state.get("best_robot_json_data") or {}
    rule_sequence = state.get("best_rule_sequence")
    score_mode = get_mapping_score_mode(state)
    best_actual_score = get_actual_score(state, fallback_mode=score_mode)
    if not isinstance(rule_sequence, list) or best_actual_score is None:
        return None
    if not robot_json_data or not robot_json_data.get("valid", False):
        return None
    return {
        "generation": state.get("best_generation"),
        "candidate_index": state.get("best_candidate_index"),
        "iteration": state.get("best_iteration"),
        "score_mode": score_mode,
        "rule_sequence": list(rule_sequence),
        "actual_score": best_actual_score,
        "actual_reward": normalize_optional_float(state.get("best_actual_reward")),
        "actual_fitness": normalize_optional_float(state.get("best_actual_fitness")),
        "predicted_score": get_predicted_score(state, fallback_mode=score_mode),
        "predicted_reward": normalize_optional_float(state.get("best_predicted_reward")),
        "structural_score": normalize_optional_float(robot_json_data.get("structural_score")),
        "robot_summary": compact_robot_json_data(robot_json_data),
    }


def make_elite_archive_entry(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    robot_json_data = record.get("robot_json_data") or {}
    score_mode = get_mapping_score_mode(record)
    actual_score = get_actual_score(record, fallback_mode=score_mode)
    rule_sequence = record.get("rule_sequence")
    if not isinstance(rule_sequence, list) or actual_score is None:
        return None
    if not isinstance(robot_json_data, dict) or not robot_json_data.get("valid", False):
        return None
    return {
        "generation": record.get("generation"),
        "candidate_index": record.get("candidate_index"),
        "iteration": record.get("iteration"),
        "score_mode": score_mode,
        "reasoning": record.get("llm_reasoning"),
        "rule_sequence": list(rule_sequence),
        "designer_rule_sequence": list(record.get("designer_rule_sequence") or rule_sequence),
        "rule_sequence_source": record.get("rule_sequence_source"),
        "actual_score": actual_score,
        "actual_reward": normalize_optional_float(record.get("actual_reward")),
        "actual_fitness": normalize_optional_float(record.get("actual_fitness")),
        "predicted_score": get_predicted_score(record, fallback_mode=score_mode),
        "predicted_reward": normalize_optional_float(record.get("predicted_reward")),
        "structural_score": normalize_optional_float(record.get("structural_score")),
        "robot_summary": compact_robot_json_data(robot_json_data),
    }


def merge_elite_archive(
    existing_archive: Sequence[Dict[str, Any]],
    new_entries: Sequence[Optional[Dict[str, Any]]],
    *,
    elite_k: int,
) -> List[Dict[str, Any]]:
    deduped: Dict[str, Dict[str, Any]] = {}
    for entry in [*existing_archive, *new_entries]:
        if not isinstance(entry, dict):
            continue
        rule_sequence = entry.get("rule_sequence")
        if not isinstance(rule_sequence, list):
            continue
        key = make_rule_sequence_cache_key(rule_sequence)
        previous = deduped.get(key)
        if previous is None or elite_archive_sort_key(entry) > elite_archive_sort_key(previous):
            deduped[key] = copy.deepcopy(entry)

    ordered = sorted(deduped.values(), key=elite_archive_sort_key, reverse=True)
    return ordered[: max(1, int(elite_k))]


def build_elite_context_text(
    elite_archive: Sequence[Dict[str, Any]],
    rule_names: Optional[Sequence[str]] = None,
) -> str:
    if not elite_archive:
        return (
            "No validated elite designs have been found yet.\n"
            "Search broadly, but prioritize legal RoboGrammar rule sequences that can be refined later.\n"
        )

    archive_score_mode = get_mapping_score_mode(elite_archive[0])
    actual_label = actual_score_label(archive_score_mode).title()
    predicted_label = predicted_score_label(archive_score_mode).title()
    lines = [
        f"Here are the current best RoboGrammar designs and their {actual_score_label(archive_score_mode)} values.",
        "Use them as few-shot examples and try to produce an even better rule sequence.",
        "",
    ]
    for idx, entry in enumerate(elite_archive):
        lines.append(f"Example {idx}:")
        lines.append(
            f"Rule sequence: {json.dumps(entry.get('rule_sequence') or [], ensure_ascii=True)}"
        )
        rule_sequence = entry.get("rule_sequence") or []
        if rule_names and isinstance(rule_sequence, list):
            lines.append(
                "Design interpretation: "
                f"{summarize_rule_sequence_motif(rule_sequence, rule_names)}"
            )
        actual_score = get_actual_score(entry, fallback_mode=archive_score_mode)
        actual_reward = normalize_optional_float(entry.get("actual_reward"))
        actual_fitness = normalize_optional_float(entry.get("actual_fitness"))
        predicted_score = get_predicted_score(entry, fallback_mode=archive_score_mode)
        if actual_score is not None:
            lines.append(f"{actual_label}: {actual_score:.4f}")
        if actual_reward is not None and archive_score_mode != "reward":
            lines.append(f"Actual reward: {actual_reward:.4f}")
        if actual_fitness is not None and archive_score_mode != "fitness":
            lines.append(f"Actual fitness: {actual_fitness:.4f}")
        if predicted_score is not None:
            lines.append(f"{predicted_label}: {predicted_score:.4f}")
        robot_summary = entry.get("robot_summary") or {}
        if robot_summary:
            lines.append(f"Robot summary: {json.dumps(robot_summary, ensure_ascii=True)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def build_population_designer_messages(
    *,
    task_name: str,
    grammar_text: str,
    max_rule_seq_len: int,
    score_mode: str,
    grammar_prompt_mode: str,
    predictor_mode: str,
    threshold: float,
    generation: int,
    candidate_index: int,
    population_size: int,
    elite_archive: Sequence[Dict[str, Any]],
    best_design: Optional[Dict[str, Any]],
    grammar_guidance: Optional[str] = None,
    generation_seen_sequences: Optional[Sequence[Sequence[int]]] = None,
) -> List[Dict[str, str]]:
    grammar_section = build_grammar_prompt_section(grammar_text, grammar_prompt_mode)
    rule_names = extract_rule_names(grammar_text)
    rule_semantics = build_rule_semantics_card(grammar_text)
    score_objective = build_score_objective_text(score_mode)
    design_heuristics = build_design_heuristics_text(score_mode)
    cold_start_examples = (
        build_cold_start_examples_text(rule_names)
        if not elite_archive
        else ""
    )
    system_prompt = (
        "You are the Designer LLM in a population-based RoboGrammar optimization loop.\n"
        "Think like a robot morphology designer: reason about bodies, limbs, joints, closure, and self-collision risk before choosing indices.\n"
        "Respond with exactly one JSON object and no markdown.\n"
        "The JSON schema is:\n"
        "{\n"
        '  "reasoning": "very short reasoning under 30 words",\n'
        '  "rule_sequence": [0, 1, 2]\n'
        "}\n"
        "Requirements:\n"
        "- reasoning must be concise and specific.\n"
        "- rule_sequence must be a non-empty list of 0-based integers.\n"
        f"- Keep the rule sequence at or below {max_rule_seq_len} steps.\n"
        "- Prefer rule sequences that can outperform the current best design.\n"
        "- In reasoning, name the intended mutation type such as topology, joint, limb geometry, or novelty.\n"
        "- Reuse strong motifs from elite examples, but avoid trivial duplicates.\n"
        "- Do not return markdown fences, commentary, or extra keys."
    )

    best_section = "No valid best design is available yet."
    if best_design:
        score_label = actual_score_label(score_mode)
        best_section = (
            "Best design so far:\n"
            f"- {score_label.replace(' ', '_')}={get_actual_score(best_design, fallback_mode=score_mode):.4f}\n"
            f"- rule_sequence={json.dumps(best_design.get('rule_sequence') or [], ensure_ascii=True)}\n"
            f"- robot_summary={json.dumps(best_design.get('robot_summary') or {}, ensure_ascii=True)}"
        )

    archive_section = build_elite_context_text(elite_archive, rule_names=rule_names)

    recent_sequences: List[List[int]] = []
    for sequence in generation_seen_sequences or []:
        if isinstance(sequence, (list, tuple)):
            recent_sequences.append([int(item) for item in sequence])
    recent_sequences = recent_sequences[-DEFAULT_DUPLICATE_SEQUENCE_WINDOW:]

    duplicate_section = "No earlier candidates from this generation yet."
    if recent_sequences:
        duplicate_section = (
            "Avoid exact duplicates of these already proposed sequences from the current generation:\n"
            + "\n".join(
                f"- {json.dumps(sequence, ensure_ascii=True)}" for sequence in recent_sequences
            )
        )

    strategy_line = f"Candidate role: {build_candidate_role_text(candidate_index, population_size)}."
    predictor_policy_line = (
        f"Predictor mode: on. Designs with {predicted_score_label(score_mode)} below {threshold:.4f} will be pruned before simulation.\n"
        if predictor_mode == "on"
        else "Predictor mode: off. Every structurally valid design will be sent to full simulation.\n"
    )

    user_prompt = (
        f"Task: {task_name}\n"
        f"Generation: {generation}\n"
        f"Candidate slot: {candidate_index + 1} / {population_size}\n"
        f"{strategy_line}\n"
        f"Goal: propose one candidate robot morphology rule sequence that maximizes {actual_score_label(score_mode)}.\n"
        f"{predictor_policy_line}"
        f"{score_objective}\n"
        f"{design_heuristics}\n"
        f"{grammar_section}"
        f"{rule_semantics + chr(10) if rule_semantics else ''}"
        f"{grammar_guidance + chr(10) if grammar_guidance else ''}"
        f"{best_section}\n\n"
        "Elite archive:\n"
        f"{archive_section}\n"
        f"{cold_start_examples + chr(10) if cold_start_examples else ''}"
        f"{duplicate_section}\n"
        "Return only the JSON object."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


# Some OpenAI-compatible providers report rate limiting with a localised message body
# instead of a 429 status. This escape is the Chinese phrase for "rate limit", kept as a
# \u escape so every source file in this package is pure ASCII.
_RATE_LIMIT_LOCALISED = "\u901f\u7387\u9650\u5236"


def is_rate_limit_error_message(message: str) -> bool:
    lowered = message.lower()
    return ("http 429" in lowered or '"code":"1302"' in lowered
            or _RATE_LIMIT_LOCALISED in message)


def is_transient_llm_error_message(message: str) -> bool:
    lowered = message.lower()
    return (
        is_rate_limit_error_message(message)
        or "timed out" in lowered
        or "timeout" in lowered
        or "read operation timed out" in lowered
    )


class ExperimentLogger:
    """Console logging plus JSONL iteration tracking and checkpointing."""

    def __init__(self, run_dir: Path, *, log_level: int = logging.INFO) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.run_dir / "iterations.jsonl"
        self.checkpoint_path = self.run_dir / "checkpoint.json"
        self.best_design_path = self.run_dir / "best_design.json"
        self.elite_archive_path = self.run_dir / "elite_archive.json"
        self.elite_context_path = self.run_dir / "elite_context.txt"

        logger_name = f"llm_optimizer.{self.run_dir}"
        self.logger = logging.getLogger(logger_name)
        self.logger.setLevel(log_level)
        self.logger.propagate = False

        if not self.logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
            self.logger.addHandler(handler)

    def info(self, message: str, *args: Any) -> None:
        self.logger.info(message, *args)

    def warning(self, message: str, *args: Any) -> None:
        self.logger.warning(message, *args)

    def error(self, message: str, *args: Any) -> None:
        self.logger.error(message, *args)

    def log_iteration(self, record: Dict[str, Any]) -> None:
        safe_record = json_safe(record)
        with self.jsonl_path.open("a", encoding="utf-8") as handle:
            json.dump(safe_record, handle, ensure_ascii=True)
            handle.write("\n")
            handle.flush()

        score_mode = normalize_score_mode(safe_record.get("score_mode"))
        self.info(
            "Iteration %s finished with status=%s score_mode=%s predicted=%s actual=%s reward=%s fitness=%s structural=%s",
            safe_record.get("iteration"),
            safe_record.get("status"),
            score_mode,
            safe_record.get("predicted_score", safe_record.get("predicted_reward")),
            safe_record.get("actual_score", safe_record.get("actual_reward")),
            safe_record.get("actual_reward"),
            safe_record.get("actual_fitness"),
            safe_record.get("structural_score"),
        )

    def save_checkpoint(
        self,
        history: List[Dict[str, str]],
        *,
        state: Optional[Dict[str, Any]] = None,
    ) -> None:
        payload = {
            "saved_at": now_iso(),
            "designer_history": history,
            "state": json_safe(state or {}),
        }
        tmp_path = self.checkpoint_path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=True)
        os.replace(tmp_path, self.checkpoint_path)

    def save_best_design(self, payload: Dict[str, Any]) -> None:
        tmp_path = self.best_design_path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(json_safe(payload), handle, indent=2, ensure_ascii=True)
        os.replace(tmp_path, self.best_design_path)

    def save_elite_archive(
        self,
        archive: Sequence[Dict[str, Any]],
        *,
        prompt_text: Optional[str] = None,
    ) -> None:
        archive_list = list(archive)
        payload = {
            "updated_at": now_iso(),
            "count": len(archive_list),
            "items": json_safe(archive_list),
        }
        tmp_path = self.elite_archive_path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=True)
        os.replace(tmp_path, self.elite_archive_path)

        if prompt_text is not None:
            tmp_text_path = self.elite_context_path.with_suffix(".tmp")
            with tmp_text_path.open("w", encoding="utf-8") as handle:
                handle.write(prompt_text)
            os.replace(tmp_text_path, self.elite_context_path)

    def load_checkpoint(self) -> Optional[Dict[str, Any]]:
        if not self.checkpoint_path.exists():
            return None

        try:
            with self.checkpoint_path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        except json.JSONDecodeError as exc:
            self.warning("Checkpoint at %s is corrupt: %s", self.checkpoint_path, exc)
            return None


class LLMInterface:
    """Dependency-light OpenAI-compatible chat wrapper with Designer history."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: Optional[str],
        designer_model: str,
        predictor_model: str,
        request_timeout: int = DEFAULT_LLM_TIMEOUT_SECONDS,
        http_retries: int = DEFAULT_HTTP_RETRIES,
        json_retries: int = DEFAULT_JSON_RETRIES,
        designer_temperature: float = 0.3,
        predictor_temperature: float = 0.0,
        designer_history: Optional[List[Dict[str, str]]] = None,
        min_request_interval_seconds: float = DEFAULT_LLM_MIN_REQUEST_INTERVAL_SECONDS,
        retry_base_delay_seconds: float = DEFAULT_LLM_RETRY_BASE_DELAY_SECONDS,
        retry_max_delay_seconds: float = DEFAULT_LLM_RETRY_MAX_DELAY_SECONDS,
        llm_thinking_mode: Optional[str] = DEFAULT_LLM_THINKING_MODE,
        designer_max_tokens: int = DEFAULT_DESIGNER_MAX_TOKENS,
        predictor_max_tokens: int = DEFAULT_PREDICTOR_MAX_TOKENS,
        designer_history_max_messages: int = DEFAULT_DESIGNER_HISTORY_MAX_MESSAGES,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or ""
        self.designer_model = designer_model
        self.predictor_model = predictor_model
        self.request_timeout = request_timeout
        self.http_retries = http_retries
        self.json_retries = json_retries
        self.designer_temperature = designer_temperature
        self.predictor_temperature = predictor_temperature
        self.designer_history = copy.deepcopy(designer_history) if designer_history else []
        self.min_request_interval_seconds = max(0.0, float(min_request_interval_seconds))
        self.retry_base_delay_seconds = max(0.0, float(retry_base_delay_seconds))
        self.retry_max_delay_seconds = max(self.retry_base_delay_seconds, float(retry_max_delay_seconds))
        self.llm_thinking_mode = llm_thinking_mode
        self.designer_max_tokens = max(1, int(designer_max_tokens))
        self.predictor_max_tokens = max(1, int(predictor_max_tokens))
        self.designer_history_max_messages = max(4, int(designer_history_max_messages))
        self._last_request_started_at = 0.0

    def initialize_designer(
        self,
        *,
        task_name: str,
        grammar_text: str,
        max_rule_seq_len: int,
        score_mode: str,
        grammar_prompt_mode: str,
        predictor_mode: str,
        threshold: float,
        grammar_guidance: Optional[str] = None,
    ) -> None:
        if self.designer_history:
            return

        grammar_section = build_grammar_prompt_section(grammar_text, grammar_prompt_mode)
        rule_names = extract_rule_names(grammar_text)
        rule_semantics = build_rule_semantics_card(grammar_text)
        score_objective = build_score_objective_text(score_mode)
        design_heuristics = build_design_heuristics_text(score_mode)
        cold_start_examples = build_cold_start_examples_text(rule_names)
        system_prompt = (
            "You are the Designer LLM in a RoboGrammar ReAct optimization loop.\n"
            "Think like a robot morphology designer: reason about bodies, limbs, joints, closure, and self-collision risk before choosing indices.\n"
            "Respond with exactly one JSON object and no markdown.\n"
            "The JSON schema is:\n"
            '{\n'
            '  "reasoning": "very short reasoning under 30 words",\n'
            '  "rule_sequence": [0, 1, 2]\n'
            "}\n"
            "Requirements:\n"
            "- reasoning must be concise and specific.\n"
            "- rule_sequence must be a non-empty list of 0-based integers.\n"
            f"- Keep the rule sequence at or below {max_rule_seq_len} steps.\n"
            "- Prefer short sequences first.\n"
            "- In reasoning, name the intended mutation type such as topology, joint, limb geometry, or novelty.\n"
            "- Use previous feedback to improve the design.\n"
            "- Do not repeat markdown fences, commentary, or extra keys."
        )
        predictor_policy_line = (
            f"Predictor mode: on. The evaluator rejects invalid designs, and structurally valid designs with {predicted_score_label(score_mode)} below {threshold:.4f} are pruned before simulation.\n"
            if predictor_mode == "on"
            else "Predictor mode: off. The evaluator rejects invalid designs, and every structurally valid design is simulated.\n"
        )
        user_prompt = (
            f"Task: {task_name}\n"
            f"Goal: propose a robot morphology rule sequence that maximizes {actual_score_label(score_mode)}.\n"
            f"{predictor_policy_line}"
            f"{score_objective}\n"
            f"{design_heuristics}\n"
            f"{grammar_section}"
            f"{rule_semantics + chr(10) if rule_semantics else ''}"
            f"{grammar_guidance + chr(10) if grammar_guidance else ''}"
            f"{cold_start_examples + chr(10) if cold_start_examples else ''}"
            "Return only the JSON object."
        )
        self.designer_history = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def append_feedback(self, feedback: str) -> None:
        self.designer_history.append({"role": "user", "content": feedback})

    def generate_design_from_messages(
        self,
        messages: Sequence[Dict[str, str]],
    ) -> DesignerProposal:
        working_messages = copy.deepcopy(list(messages))
        last_error: Optional[Exception] = None

        for attempt in range(1, self.json_retries + 1):
            raw_response = self._chat_completion(
                model=self.designer_model,
                messages=working_messages,
                temperature=self.designer_temperature,
                max_tokens=self.designer_max_tokens,
            )
            try:
                parsed = parse_json_object(raw_response)
                reasoning = parsed.get("reasoning")
                if not isinstance(reasoning, str) or not reasoning.strip():
                    raise ValueError("Missing non-empty 'reasoning' string.")
                rule_sequence = validate_rule_sequence(parsed.get("rule_sequence"))
                return DesignerProposal(
                    reasoning=reasoning.strip(),
                    rule_sequence=rule_sequence,
                    raw_response=raw_response,
                )
            except Exception as exc:
                last_error = exc
                if attempt >= self.json_retries:
                    break
                working_messages.extend(
                    [
                        {"role": "assistant", "content": raw_response},
                        {
                            "role": "user",
                            "content": (
                                "Your last reply was invalid. Return only a JSON object with keys "
                                '"reasoning" (string) and "rule_sequence" (non-empty list of integers).'
                            ),
                        },
                    ]
                )

        raise LLMInterfaceError(f"Designer response remained invalid after retries: {last_error}")

    def generate_design(self) -> DesignerProposal:
        if not self.designer_history:
            raise LLMInterfaceError("Designer history is empty. Call initialize_designer first.")

        proposal = self.generate_design_from_messages(self._build_designer_context_messages())
        self.designer_history.append({"role": "assistant", "content": proposal.raw_response})
        return proposal

    def _build_designer_context_messages(self) -> List[Dict[str, str]]:
        if len(self.designer_history) <= self.designer_history_max_messages:
            return copy.deepcopy(self.designer_history)

        head = self.designer_history[:2]
        tail_budget = self.designer_history_max_messages - len(head)
        tail = self.designer_history[-tail_budget:] if tail_budget > 0 else []
        return copy.deepcopy(head + tail)

    def predict_score(
        self,
        rule_sequence: Sequence[int],
        *,
        task_name: str,
        score_mode: str,
    ) -> float:
        actual_label = actual_score_label(score_mode)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a surrogate score predictor for RoboGrammar. "
                    f"Estimate the expected {score_name(score_mode)} of the rule sequence for the given task. "
                    "Return only a single floating-point number and nothing else."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Task: {task_name}\n"
                    f"Target metric: {actual_label}\n"
                    f"{build_score_objective_text(score_mode)}\n"
                    f"Rule sequence JSON: {json.dumps(list(rule_sequence), ensure_ascii=True)}"
                ),
            },
        ]

        last_error: Optional[Exception] = None
        working_messages = copy.deepcopy(messages)
        for attempt in range(1, self.json_retries + 1):
            raw_response = self._chat_completion(
                model=self.predictor_model,
                messages=working_messages,
                temperature=self.predictor_temperature,
                max_tokens=self.predictor_max_tokens,
            )
            try:
                return parse_strict_float(raw_response)
            except Exception as exc:
                last_error = exc
                if attempt >= self.json_retries:
                    break
                working_messages.extend(
                    [
                        {"role": "assistant", "content": raw_response},
                        {
                            "role": "user",
                            "content": "Return only a numerical float such as 1.234 or -2.0.",
                        },
                    ]
                )

        raise LLMInterfaceError(f"Predictor response remained invalid after retries: {last_error}")

    def predict_reward(self, rule_sequence: Sequence[int], *, task_name: str) -> float:
        return self.predict_score(rule_sequence, task_name=task_name, score_mode="reward")

    def _chat_completion(
        self,
        *,
        model: str,
        messages: Sequence[Dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": int(max_tokens),
        }
        if DEFAULT_LLM_STOP_SEQUENCES:
            payload["stop"] = list(DEFAULT_LLM_STOP_SEQUENCES)
        if self.llm_thinking_mode in {"enabled", "disabled"}:
            payload["thinking"] = {"type": self.llm_thinking_mode}
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_error: Optional[Exception] = None
        for attempt in range(1, self.http_retries + 1):
            self._wait_for_request_slot()
            request = urllib_request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib_request.urlopen(request, timeout=self.request_timeout) as response:
                    raw_payload = response.read().decode("utf-8")
                parsed = json.loads(raw_payload)
                content = self._extract_message_content(parsed)
                if not content:
                    raise LLMInterfaceError("Response did not contain assistant content.")
                return content
            except urllib_error.HTTPError as exc:
                response_body = exc.read().decode("utf-8", errors="replace")
                last_error = LLMInterfaceError(f"HTTP {exc.code}: {response_body}")
                if exc.code in {408, 409, 429, 500, 502, 503, 504} and attempt < self.http_retries:
                    retry_after = self._extract_retry_after_seconds(exc)
                    time.sleep(self._compute_backoff_delay(attempt, retry_after_seconds=retry_after))
                    continue
                break
            except (urllib_error.URLError, TimeoutError, json.JSONDecodeError, LLMInterfaceError) as exc:
                last_error = exc
                if attempt < self.http_retries:
                    time.sleep(self._compute_backoff_delay(attempt))
                    continue
                break

        raise LLMInterfaceError(f"LLM request failed: {last_error}")

    def _wait_for_request_slot(self) -> None:
        now = time.time()
        elapsed = now - self._last_request_started_at
        remaining = self.min_request_interval_seconds - elapsed
        if remaining > 0:
            time.sleep(remaining)
        self._last_request_started_at = time.time()

    def _compute_backoff_delay(
        self,
        attempt: int,
        *,
        retry_after_seconds: Optional[float] = None,
    ) -> float:
        exponential = self.retry_base_delay_seconds * (2 ** max(0, attempt - 1))
        delay = min(exponential, self.retry_max_delay_seconds)
        delay += random.uniform(0.5, 2.5)
        if retry_after_seconds is not None:
            delay = max(delay, retry_after_seconds)
        return delay

    @staticmethod
    def _extract_retry_after_seconds(exc: urllib_error.HTTPError) -> Optional[float]:
        header_value = exc.headers.get("Retry-After")
        if not header_value:
            return None
        try:
            return max(0.0, float(header_value))
        except ValueError:
            return None

    @staticmethod
    def _extract_message_content(response_payload: Dict[str, Any]) -> str:
        choices = response_payload.get("choices")
        if not choices:
            raise LLMInterfaceError("Missing 'choices' in chat completion response.")

        message = choices[0].get("message", {})
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text_parts.append(item.get("text", ""))
            joined = "".join(text_parts).strip()
            if joined:
                return joined
        raise LLMInterfaceError("Unsupported message content format.")


def generate_feedback(
    *,
    iteration: int,
    rule_sequence: Sequence[int],
    score_mode: str,
    predicted_score: Optional[float],
    threshold: float,
    actual_score: Optional[float],
    previous_actual_score: Optional[float],
    robot_json_data: Optional[Dict[str, Any]],
    error_message: Optional[str] = None,
    pruned: bool = False,
    invalid_before_prediction: bool = False,
    structural_score: Optional[float] = None,
    previous_structural_score: Optional[float] = None,
) -> str:
    rule_json = json.dumps(list(rule_sequence), ensure_ascii=True)
    actual_label = actual_score_label(score_mode)
    predicted_label = predicted_score_label(score_mode)
    predicted_note = (
        f" {predicted_label.title()} was {predicted_score:.4f}."
        if predicted_score is not None
        else ""
    )
    repair_note = ""
    if robot_json_data:
        designer_rule_sequence = robot_json_data.get("designer_rule_sequence")
        if (
            isinstance(designer_rule_sequence, list)
            and designer_rule_sequence != list(rule_sequence)
        ):
            repair_note = (
                " Local repair/completion changed the Designer proposal "
                f"from {json.dumps(designer_rule_sequence, ensure_ascii=True)} to {rule_json}."
            )
    diagnostics_note = build_feedback_diagnostics(robot_json_data)
    next_design_directive = (
        "Next design directive: keep the legal prefix if one exists, choose a legal next action, "
        "close all nonterminals, avoid self-collision, and make a non-duplicate morphology change."
    )

    if error_message:
        return (
            f"Iteration {iteration} encountered an environment error while evaluating {rule_json}: {error_message}. "
            f"{next_design_directive} Return a new JSON object."
        )

    if pruned:
        return (
            f"Negative reflection feedback: the predictor estimated {score_name(score_mode)} {predicted_score:.4f} for "
            f"{rule_json}, which is below the pruning threshold {threshold:.4f}. "
            "Reflect on which morphology choices likely make the design weak or incomplete. "
            f"{next_design_directive} Return a new JSON object with revised reasoning and rule_sequence."
        )

    if invalid_before_prediction:
        structural_note = ""
        if structural_score is not None:
            structural_note = f" structural_score={structural_score:.4f}."
            if previous_structural_score is not None:
                delta = structural_score - previous_structural_score
                structural_note += f" Previous invalid structural_score={previous_structural_score:.4f}, delta={delta:.4f}."
        return (
            f"Negative reflection feedback: design {rule_json} is invalid before {score_name(score_mode)} prediction. "
            f"{repair_note}{structural_note}{diagnostics_note}\n"
            "Repair plan: keep only executed_rule_sequence, then change the failed step onward using "
            "available_actions_at_failure when provided. "
            f"{next_design_directive} Return a new JSON object."
        )

    validity_note = ""
    if robot_json_data:
        if not robot_json_data.get("valid", True):
            validity_note = (
                f" The evaluated design was invalid. Details: {json.dumps(robot_json_data, ensure_ascii=True)}.{repair_note}"
            )
        else:
            compact_summary = {
                "graph_node_count": robot_json_data.get("graph_node_count"),
                "graph_edge_count": robot_json_data.get("graph_edge_count"),
                "link_count": robot_json_data.get("link_count"),
                "joint_count": robot_json_data.get("joint_count"),
            }
            validity_note = f" Robot summary: {json.dumps(compact_summary, ensure_ascii=True)}.{repair_note}"

    if actual_score is None:
        return (
            f"Iteration {iteration} could not obtain an {actual_label} for {rule_json}.{validity_note}{diagnostics_note}\n"
            f"{next_design_directive} Return a different JSON object."
        )

    if robot_json_data and not robot_json_data.get("valid", True):
        structural_note = ""
        if structural_score is not None:
            structural_note = f" structural_score={structural_score:.4f}."
            if previous_structural_score is not None:
                delta = structural_score - previous_structural_score
                structural_note += f" Previous invalid structural_score={previous_structural_score:.4f}, delta={delta:.4f}."
        return (
            f"Negative reflection feedback: evaluated design {rule_json} is still invalid with "
            f"{actual_label.replace(' ', '_')}={actual_score:.4f}.{validity_note}{structural_note}{diagnostics_note}\n"
            "Repair plan: use the structural details to reduce remaining nonterminals or remove collisions. "
            f"{next_design_directive} Return a revised JSON object."
        )

    if previous_actual_score is None:
        return (
            f"Iteration {iteration} established a baseline: {actual_label.replace(' ', '_')}={actual_score:.4f} "
            f"for design {rule_json}.{predicted_note}{validity_note} "
            "Reflect on the result and propose a refined JSON object."
        )

    delta = actual_score - previous_actual_score
    if delta > 0:
        return (
            f"Positive reinforcement feedback: {actual_label} improved from {previous_actual_score:.4f} "
            f"to {actual_score:.4f} for design {rule_json}.{predicted_note}{validity_note} "
            "Keep the beneficial structure, then explore a nearby but stronger morphology in your next JSON object."
        )

    if delta < 0:
        return (
            f"Negative reflection feedback: {actual_label} dropped from {previous_actual_score:.4f} "
            f"to {actual_score:.4f} for design {rule_json}.{predicted_note}{validity_note} "
            "Identify the inefficient morphology choice, reverse or modify that rule choice, "
            "and return a better JSON object."
        )

    return (
        f"Neutral feedback: {actual_label} stayed at {actual_score:.4f} for design {rule_json}. "
        f"{predicted_note}{validity_note} "
        "Diversify the morphology while keeping any stable substructure, then return a new JSON object."
    )


def summarize_robot_object(robot: Any) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}

    links = getattr(robot, "links", None)
    if links is not None:
        links = list(links)
        summary["link_count"] = len(links)
        summary["links"] = []
        for idx, link in enumerate(links[:32]):
            link_summary = {"index": idx}
            for attr in ("name", "length", "radius", "density"):
                if hasattr(link, attr):
                    link_summary[attr] = json_safe(getattr(link, attr))
            summary["links"].append(link_summary)

    joints = getattr(robot, "joints", None)
    if joints is not None:
        joints = list(joints)
        summary["joint_count"] = len(joints)

    return summary


def summarize_graph_state(
    *,
    rd: Any,
    rules: Sequence[Any],
    graph: Any,
    rule_sequence: Sequence[int],
    executed_seq: Sequence[int],
    get_applicable_matches: Any,
) -> Dict[str, Any]:
    node_count = len(getattr(graph, "nodes", []))
    edge_count = len(getattr(graph, "edges", []))
    nonterminal_node_count = sum(
        1 for node in getattr(graph, "nodes", []) if node.attrs.shape == rd.LinkShape.NONE
    )
    nonterminal_edge_count = sum(
        1 for edge in getattr(graph, "edges", []) if edge.attrs.joint_type == rd.JointType.NONE
    )
    remaining_nonterminal_count = nonterminal_node_count + nonterminal_edge_count
    total_graph_elements = max(1, node_count + edge_count)
    completion_ratio = max(
        0.0,
        min(1.0, 1.0 - (remaining_nonterminal_count / float(total_graph_elements))),
    )
    legal_prefix_ratio = len(executed_seq) / float(max(1, len(rule_sequence)))

    return {
        "rule_sequence": list(rule_sequence),
        "executed_rule_sequence": list(executed_seq),
        "graph_node_count": node_count,
        "graph_edge_count": edge_count,
        "nonterminal_node_count": nonterminal_node_count,
        "nonterminal_edge_count": nonterminal_edge_count,
        "remaining_nonterminal_count": remaining_nonterminal_count,
        "total_graph_elements": total_graph_elements,
        "completion_ratio": completion_ratio,
        "legal_prefix_ratio": legal_prefix_ratio,
        "available_actions_at_failure": get_available_action_indices(
            rules,
            graph,
            get_applicable_matches,
        ),
    }


def compute_structural_score(
    *,
    completion_ratio: float,
    legal_prefix_ratio: float,
    invalid_rule: bool = False,
    has_nonterminals: bool = False,
    self_collision: bool = False,
) -> float:
    score = 0.65 * completion_ratio + 0.35 * legal_prefix_ratio
    if invalid_rule:
        score -= 0.35
    if has_nonterminals:
        score -= 0.15
    if self_collision:
        score -= 0.25
    return round(max(-1.0, min(1.0, score)), 4)


def build_rule_search_context(repo_root: Path, grammar_file: str) -> Dict[str, Any]:
    deps = load_robogrammar_dependencies(repo_root)
    rd = deps["rd"]
    grammar_path = resolve_repo_path(grammar_file, repo_root)
    graphs = rd.load_graphs(str(grammar_path))
    rules = [rd.create_rule_from_graph(graph) for graph in graphs]

    rule_names = []
    try:
        rule_names = extract_rule_names(read_text_file(grammar_path))
    except Exception:
        rule_names = []

    if len(rule_names) < len(rules):
        rule_names = list(rule_names) + [f"rule_{idx}" for idx in range(len(rule_names), len(rules))]

    return {
        **deps,
        "grammar_path": grammar_path,
        "rules": rules,
        "rule_names": rule_names,
    }


def analyze_rule_sequence_with_context(
    *,
    context: Dict[str, Any],
    rule_sequence: Sequence[int],
) -> Dict[str, Any]:
    rd = context["rd"]
    rules = context["rules"]
    grammar_path = context["grammar_path"]
    build_normalized_robot = context["build_normalized_robot"]
    get_applicable_matches = context["get_applicable_matches"]
    has_nonterminals = context["has_nonterminals"]
    make_initial_graph = context["make_initial_graph"]
    presimulate = context["presimulate"]

    graph = make_initial_graph()
    executed_seq: List[int] = []

    for step_idx, action in enumerate(rule_sequence):
        if action < 0 or action >= len(rules):
            graph_state = summarize_graph_state(
                rd=rd,
                rules=rules,
                graph=graph,
                rule_sequence=rule_sequence,
                executed_seq=executed_seq,
                get_applicable_matches=get_applicable_matches,
            )
            robot_json_data = {
                "valid": False,
                "failed_step": step_idx,
                "rule_count": len(rules),
                **graph_state,
                "structural_score": compute_structural_score(
                    completion_ratio=graph_state["completion_ratio"],
                    legal_prefix_ratio=graph_state["legal_prefix_ratio"],
                    invalid_rule=True,
                ),
            }
            return {
                "ok": False,
                "error_type": "invalid_rule_sequence",
                "error": f"Action {action} is out of range for {len(rules)} rules.",
                "robot_json_data": robot_json_data,
            }

        matches = list(get_applicable_matches(rules[action], graph))
        if not matches:
            graph_state = summarize_graph_state(
                rd=rd,
                rules=rules,
                graph=graph,
                rule_sequence=rule_sequence,
                executed_seq=executed_seq,
                get_applicable_matches=get_applicable_matches,
            )
            robot_json_data = {
                "valid": False,
                "failed_step": step_idx,
                "rule_count": len(rules),
                **graph_state,
                "structural_score": compute_structural_score(
                    completion_ratio=graph_state["completion_ratio"],
                    legal_prefix_ratio=graph_state["legal_prefix_ratio"],
                    invalid_rule=True,
                ),
            }
            return {
                "ok": False,
                "error_type": "invalid_rule_sequence",
                "error": f"Rule {action} is not applicable at step {step_idx}.",
                "robot_json_data": robot_json_data,
            }

        graph = rd.apply_rule(rules[action], graph, matches[0])
        executed_seq.append(action)

    graph_state = summarize_graph_state(
        rd=rd,
        rules=rules,
        graph=graph,
        rule_sequence=rule_sequence,
        executed_seq=executed_seq,
        get_applicable_matches=get_applicable_matches,
    )
    robot_json_data: Dict[str, Any] = {
        "valid": True,
        "grammar_file": str(grammar_path),
        "rule_count": len(rules),
        **graph_state,
    }
    robot_json_data["has_nonterminals"] = bool(has_nonterminals(graph))

    if has_nonterminals(graph):
        robot_json_data["valid"] = False
        robot_json_data["reason"] = "Graph still contains non-terminals."
        robot_json_data["structural_score"] = compute_structural_score(
            completion_ratio=graph_state["completion_ratio"],
            legal_prefix_ratio=graph_state["legal_prefix_ratio"],
            has_nonterminals=True,
        )
        return {
            "ok": False,
            "error_type": "invalid_design",
            "error": robot_json_data["reason"],
            "robot_json_data": robot_json_data,
        }

    robot = build_normalized_robot(graph)
    robot_json_data.update(summarize_robot_object(robot))

    _, has_self_collision = presimulate(robot)
    robot_json_data["self_collision"] = bool(has_self_collision)
    if has_self_collision:
        robot_json_data["valid"] = False
        robot_json_data["reason"] = "Self-collision detected."
        robot_json_data["structural_score"] = compute_structural_score(
            completion_ratio=graph_state["completion_ratio"],
            legal_prefix_ratio=graph_state["legal_prefix_ratio"],
            self_collision=True,
        )
        return {
            "ok": False,
            "error_type": "invalid_design",
            "error": robot_json_data["reason"],
            "robot_json_data": robot_json_data,
        }

    robot_json_data["structural_score"] = compute_structural_score(
        completion_ratio=graph_state["completion_ratio"],
        legal_prefix_ratio=graph_state["legal_prefix_ratio"],
    )
    return {
        "ok": True,
        "error_type": None,
        "error": None,
        "robot_json_data": robot_json_data,
    }


def rank_search_candidate(result: Dict[str, Any]) -> Tuple[float, float, float, float]:
    robot_json_data = result.get("robot_json_data") or {}
    structural_score = normalize_optional_float(robot_json_data.get("structural_score")) or -1.0
    remaining_nonterminal_count = float(robot_json_data.get("remaining_nonterminal_count", 10 ** 6))
    completion_ratio = float(robot_json_data.get("completion_ratio", 0.0))
    valid_bonus = 2.0 if robot_json_data.get("valid", False) else 0.0
    return (
        valid_bonus + structural_score,
        -remaining_nonterminal_count,
        completion_ratio,
        -float(len(robot_json_data.get("rule_sequence", []))),
    )


def locally_repair_and_complete_rule_sequence(
    *,
    repo_root: Path,
    grammar_file: str,
    proposed_rule_sequence: Sequence[int],
    max_total_steps: int,
    beam_width: int,
    max_extra_steps: int,
    max_actions_per_state: int,
) -> Dict[str, Any]:
    context = build_rule_search_context(repo_root, grammar_file)
    initial_result = analyze_rule_sequence_with_context(
        context=context,
        rule_sequence=proposed_rule_sequence,
    )

    proposed_rule_sequence = list(proposed_rule_sequence)
    if initial_result["ok"] and (initial_result.get("robot_json_data") or {}).get("valid", False):
        return {
            "rule_sequence": proposed_rule_sequence,
            "analysis": initial_result,
            "source": "designer_original",
            "designer_rule_sequence": proposed_rule_sequence,
            "salvaged_prefix_length": len(proposed_rule_sequence),
            "completion_found": True,
        }

    executed_prefix = list((initial_result.get("robot_json_data") or {}).get("executed_rule_sequence") or [])
    prefix_result = analyze_rule_sequence_with_context(
        context=context,
        rule_sequence=executed_prefix,
    )

    best_sequence = list(executed_prefix)
    best_result = prefix_result
    beam: List[Tuple[List[int], Dict[str, Any]]] = [(list(executed_prefix), prefix_result)]
    seen_scores: Dict[Tuple[int, ...], Tuple[float, float, float, float]] = {
        tuple(executed_prefix): rank_search_candidate(prefix_result)
    }

    remaining_budget = max(0, min(max_extra_steps, max_total_steps - len(executed_prefix)))
    for _ in range(remaining_budget):
        expanded: List[Tuple[List[int], Dict[str, Any]]] = []
        for current_sequence, current_result in beam:
            current_robot_json = current_result.get("robot_json_data") or {}
            if current_result["ok"] and current_robot_json.get("valid", False):
                return {
                    "rule_sequence": current_sequence,
                    "analysis": current_result,
                    "source": "local_completion",
                    "designer_rule_sequence": proposed_rule_sequence,
                    "salvaged_prefix_length": len(executed_prefix),
                    "completion_found": True,
                }

            available_actions = list(current_robot_json.get("available_actions_at_failure") or [])
            if not available_actions:
                continue

            child_candidates: List[Tuple[Tuple[float, float, float, float], List[int], Dict[str, Any]]] = []
            for action in available_actions:
                next_sequence = list(current_sequence) + [int(action)]
                if len(next_sequence) > max_total_steps:
                    continue
                next_result = analyze_rule_sequence_with_context(
                    context=context,
                    rule_sequence=next_sequence,
                )
                next_rank = rank_search_candidate(next_result)
                child_candidates.append((next_rank, next_sequence, next_result))

            child_candidates.sort(key=lambda item: item[0], reverse=True)
            for _, next_sequence, next_result in child_candidates[:max_actions_per_state]:
                expanded.append((next_sequence, next_result))

        if not expanded:
            break

        expanded.sort(key=lambda item: rank_search_candidate(item[1]), reverse=True)
        next_beam: List[Tuple[List[int], Dict[str, Any]]] = []
        for next_sequence, next_result in expanded:
            key = tuple(next_sequence)
            next_rank = rank_search_candidate(next_result)
            previous_rank = seen_scores.get(key)
            if previous_rank is not None and previous_rank >= next_rank:
                continue
            seen_scores[key] = next_rank

            if rank_search_candidate(next_result) > rank_search_candidate(best_result):
                best_sequence = list(next_sequence)
                best_result = next_result

            if next_result["ok"] and (next_result.get("robot_json_data") or {}).get("valid", False):
                return {
                    "rule_sequence": list(next_sequence),
                    "analysis": next_result,
                    "source": "local_completion",
                    "designer_rule_sequence": proposed_rule_sequence,
                    "salvaged_prefix_length": len(executed_prefix),
                    "completion_found": True,
                }

            next_beam.append((list(next_sequence), next_result))
            if len(next_beam) >= beam_width:
                break
        beam = next_beam
        if not beam:
            break

    if rank_search_candidate(prefix_result) > rank_search_candidate(best_result):
        best_sequence = list(executed_prefix)
        best_result = prefix_result

    source = "designer_original" if best_sequence == proposed_rule_sequence else "local_completion_partial"
    return {
        "rule_sequence": best_sequence,
        "analysis": best_result,
        "source": source,
        "designer_rule_sequence": proposed_rule_sequence,
        "salvaged_prefix_length": len(executed_prefix),
        "completion_found": False,
    }


def load_robogrammar_dependencies(repo_root: Path) -> Dict[str, Any]:
    robo_root = repo_root / "RoboGrammar"
    examples_dir = robo_root / "examples"
    design_search_dir = examples_dir / "design_search"
    binding_paths = discover_pyrobotdesign_paths(repo_root)

    for path in [*binding_paths, examples_dir, design_search_dir]:
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)

    os.environ.setdefault("ROBOT_DESIGN_DATA_DIR", str((robo_root / "data").resolve()))

    import pyrobotdesign as rd  # type: ignore
    import tasks  # type: ignore
    # Additive: register the extended DesignArena terrains (db_terrains.py) as
    # attributes of the `tasks` module so getattr(tasks, task_name) resolves them.
    # Purely additive (base terrains unchanged) and guarded so a db_terrains load
    # failure never breaks the core RoboGrammar terrains.
    try:
        _db_cands = []
        try:
            _db_cands.append(str((repo_root / "terrains").resolve()))
        except Exception:
            pass
        # Absolute fallback: the DesignBench tree is bind-mounted into the eval
        # container, so db_terrains resolves even when repo_root defaults to /app
        # (in which case repo_root/"terrains" does not exist inside the container).
        # $DESIGNBENCH_ROOT is exported by run_design_agent.sh; if it is unset we
        # fall back to the directory that holds this file.
        _db_root = os.environ.get("DESIGNBENCH_ROOT") or os.path.dirname(os.path.abspath(__file__))
        _db_cands.append(os.path.join(_db_root, "terrains"))
        for _d in _db_cands:
            if _d not in sys.path:
                sys.path.insert(0, _d)
        import db_terrains  # type: ignore
        for _name in ("BeamsTask", "LooseGravelTask", "SlipperySlopeTask",
                      "NarrowBridgeTask", "BoulderFieldTask"):
            _cls = getattr(db_terrains, _name, None)
            if _cls is not None and not hasattr(tasks, _name):
                setattr(tasks, _name, _cls)
    except Exception:
        pass
    from design_search import (  # type: ignore
        build_normalized_robot,
        get_applicable_matches,
        has_nonterminals,
        make_initial_graph,
        presimulate,
        simulate,
    )

    return {
        "rd": rd,
        "tasks": tasks,
        "build_normalized_robot": build_normalized_robot,
        "get_applicable_matches": get_applicable_matches,
        "has_nonterminals": has_nonterminals,
        "make_initial_graph": make_initial_graph,
        "presimulate": presimulate,
        "simulate": simulate,
    }


def build_designer_guidance(
    repo_root: Path,
    grammar_file: str,
    grammar_text: str,
) -> str:
    guidance_lines: List[str] = []

    try:
        deps = load_robogrammar_dependencies(repo_root)
        rd = deps["rd"]
        get_applicable_matches = deps["get_applicable_matches"]
        make_initial_graph = deps["make_initial_graph"]

        grammar_path = resolve_repo_path(grammar_file, repo_root)
        graphs = rd.load_graphs(str(grammar_path))
        rules = [rd.create_rule_from_graph(graph) for graph in graphs]
        initial_graph = make_initial_graph()
        initial_actions = get_available_action_indices(rules, initial_graph, get_applicable_matches)
        guidance_lines.append(f"Valid first actions from the initial state: {initial_actions}")

        if initial_actions:
            first_action = initial_actions[0]
            matches = list(get_applicable_matches(rules[first_action], initial_graph))
            if matches:
                next_graph = rd.apply_rule(rules[first_action], initial_graph, matches[0])
                next_actions = get_available_action_indices(rules, next_graph, get_applicable_matches)
                guidance_lines.append(
                    f"If you choose action {first_action} first, valid next actions include: {next_actions}"
                )

        guidance_lines.append(
            "Hard constraint: every action in rule_sequence must be applicable at its step. "
            "If feedback reports failed_step or available_actions_at_failure, keep only the executed prefix "
            "and choose the next action from the reported available actions."
        )
    except Exception as exc:
        guidance_lines.append(f"Local grammar guidance unavailable: {exc}")

    return "\n".join(guidance_lines)


def fast_precheck_rule_sequence(
    *,
    repo_root: Path,
    rule_sequence: Sequence[int],
    task_name: str,
    grammar_file: str,
    no_noise: bool,
) -> Dict[str, Any]:
    context = build_rule_search_context(repo_root, grammar_file)
    result = analyze_rule_sequence_with_context(
        context=context,
        rule_sequence=rule_sequence,
    )
    robot_json_data = dict(result.get("robot_json_data") or {})
    robot_json_data["task"] = task_name
    result["robot_json_data"] = robot_json_data
    return result


def save_objective_weights(objective_fn: Any) -> Dict[str, Any]:
    import numpy as np

    weights: Dict[str, Any] = {}
    for attr in ("base_dir_weight", "base_up_weight", "base_vel_weight"):
        if hasattr(objective_fn, attr):
            weights[attr] = np.array(getattr(objective_fn, attr), copy=True)
    if hasattr(objective_fn, "power_weight"):
        weights["power_weight"] = float(getattr(objective_fn, "power_weight"))
    return weights


def restore_objective_weights(objective_fn: Any, weights: Dict[str, Any]) -> None:
    for attr, value in weights.items():
        setattr(objective_fn, attr, value)


def configure_forward_fitness_objective(task: Any) -> Dict[str, Any]:
    """Switch RoboGrammar MPC to a forward-dominant objective for fitness mode."""
    import numpy as np

    objective_fn = task.get_objective_fn()
    saved_weights = save_objective_weights(objective_fn)
    if hasattr(objective_fn, "base_vel_weight"):
        base_vel_weight = np.zeros_like(getattr(objective_fn, "base_vel_weight"))
        base_vel_weight[0] = FITNESS_MPC_BASE_VEL_WEIGHT
        objective_fn.base_vel_weight = base_vel_weight
    if hasattr(objective_fn, "power_weight"):
        objective_fn.power_weight = 0.0
    return saved_weights


def replay_input_sequence_metrics(
    *,
    rd: Any,
    robot: Any,
    task: Any,
    input_sequence: Any,
    presimulate: Any,
    objective_fn: Optional[Any] = None,
) -> Dict[str, float]:
    import numpy as np

    robot_init_pos, has_self_collision = presimulate(robot)
    if has_self_collision:
        return {
            "actual_fitness": -2.0,
            "forward_velocity_mean": -2.0,
            "forward_velocity_sum": -2.0,
            "forward_distance": -2.0,
            "objective_mean": -2.0 if objective_fn is not None else None,
        }

    sim = rd.BulletSimulation(task.time_step)
    task.add_terrain(sim)
    sim.add_robot(robot, robot_init_pos, rd.Quaterniond(0.0, 0.0, 1.0, 0.0))
    robot_idx = sim.find_robot_index(robot)
    dof_count = sim.get_robot_dof_count(robot_idx)

    sequence_array = np.asarray(input_sequence)
    if sequence_array.ndim != 2 or sequence_array.shape[0] != dof_count:
        raise ValueError(
            f"Unexpected input_sequence shape {sequence_array.shape}; expected ({dof_count}, T)."
        )

    base_vel = np.zeros(6, order="f")
    base_tf = np.zeros((4, 4), order="f")
    sim.get_link_transform(robot_idx, 0, base_tf)
    initial_x = float(base_tf[0, 3])

    forward_velocities: List[float] = []
    objective_values: List[float] = []
    for j in range(task.episode_len):
        joint_targets = sequence_array[:, j].reshape(-1, 1)
        for k in range(task.interval):
            sim.set_joint_targets(robot_idx, joint_targets)
            task.add_noise(sim, j * task.interval + k)
            sim.step()
            sim.get_link_velocity(robot_idx, 0, base_vel)
            forward_velocities.append(float(base_vel[3]))
            if objective_fn is not None:
                objective_values.append(float(objective_fn(sim)))

    if not forward_velocities:
        return {
            "actual_fitness": 0.0,
            "forward_velocity_mean": 0.0,
            "forward_velocity_sum": 0.0,
            "forward_distance": 0.0,
            "objective_mean": 0.0 if objective_fn is not None else None,
        }

    sim.get_link_transform(robot_idx, 0, base_tf)
    final_x = float(base_tf[0, 3])
    forward_velocity_mean = float(sum(forward_velocities) / len(forward_velocities))
    forward_velocity_sum = float(sum(forward_velocities))
    objective_mean = (
        float(sum(objective_values) / len(objective_values))
        if objective_values
        else None
    )
    return {
        "actual_fitness": float(forward_velocity_mean * ROBOMORPH_FORWARD_FITNESS_SCALE),
        "forward_velocity_mean": forward_velocity_mean,
        "forward_velocity_sum": forward_velocity_sum,
        "forward_distance": float(final_x - initial_x),
        "objective_mean": objective_mean,
    }


def compute_forward_fitness_from_input_sequence(
    *,
    rd: Any,
    robot: Any,
    task: Any,
    input_sequence: Any,
    presimulate: Any,
) -> float:
    metrics = replay_input_sequence_metrics(
        rd=rd,
        robot=robot,
        task=task,
        input_sequence=input_sequence,
        presimulate=presimulate,
    )
    return float(metrics["actual_fitness"])


def evaluate_rule_sequence_locally(
    *,
    repo_root: Path,
    rule_sequence: Sequence[int],
    task_name: str,
    grammar_file: str,
    mpc_procs: int,
    opt_seed: int,
    no_noise: bool,
    score_mode: str,
) -> Dict[str, Any]:
    context = build_rule_search_context(repo_root, grammar_file)
    tasks_module = context["tasks"]
    simulate = context["simulate"]
    build_normalized_robot = context["build_normalized_robot"]
    grammar_path = context["grammar_path"]

    if not grammar_path.exists():
        raise FileNotFoundError(f"Grammar file not found: {grammar_path}")

    task_class = getattr(tasks_module, task_name)
    if no_noise:
        try:
            task = task_class(force_std=0.0, torque_std=0.0)
        except TypeError:
            task = task_class()
    else:
        task = task_class()

    analysis = analyze_rule_sequence_with_context(
        context=context,
        rule_sequence=rule_sequence,
    )
    robot_json_data = dict(analysis.get("robot_json_data") or {})
    robot_json_data["task"] = task_name

    if not analysis["ok"]:
        invalid_score = -2.0
        robot_json_data["score_mode"] = normalize_score_mode(score_mode)
        robot_json_data["actual_score"] = invalid_score
        robot_json_data["actual_reward"] = invalid_score
        robot_json_data["actual_fitness"] = invalid_score
        return {
            "success": True,
            "score_mode": normalize_score_mode(score_mode),
            "actual_score": invalid_score,
            "actual_reward": invalid_score,
            "actual_fitness": invalid_score,
            "error_type": analysis.get("error_type"),
            "error": analysis.get("error"),
            "robot_json_data": robot_json_data,
        }

    graph = context["make_initial_graph"]()
    for action in rule_sequence:
        matches = list(context["get_applicable_matches"](context["rules"][action], graph))
        graph = context["rd"].apply_rule(context["rules"][action], graph, matches[0])
    robot = build_normalized_robot(graph)

    normalized_score_mode = normalize_score_mode(score_mode)
    objective_fn = task.get_objective_fn()
    original_objective_weights = save_objective_weights(objective_fn)
    controller_objective = "robogrammar_reward"
    optimizer_score: Optional[float] = None
    replay_metrics: Dict[str, Any] = {}

    try:
        if normalized_score_mode == "fitness":
            controller_objective = "forward_dominant_stable"
            configure_forward_fitness_objective(task)

        input_sequence, optimizer_score = simulate(
            robot,
            task,
            opt_seed,
            mpc_procs,
            episode_count=1,
        )

        if optimizer_score is None or optimizer_score > task.result_bound:
            actual_reward = -2.0
            actual_fitness = -2.0
        else:
            replay_metrics = replay_input_sequence_metrics(
                rd=context["rd"],
                robot=robot,
                task=task,
                input_sequence=input_sequence,
                presimulate=context["presimulate"],
                objective_fn=objective_fn,
            )
            actual_fitness = float(replay_metrics["actual_fitness"])

            if normalized_score_mode == "fitness":
                # Report original RoboGrammar reward as a secondary metric,
                # while selecting by RoboMorph-style forward fitness.
                restore_objective_weights(objective_fn, original_objective_weights)
                reward_replay_metrics = replay_input_sequence_metrics(
                    rd=context["rd"],
                    robot=robot,
                    task=task,
                    input_sequence=input_sequence,
                    presimulate=context["presimulate"],
                    objective_fn=objective_fn,
                )
                replay_metrics["robogrammar_reward_mean"] = reward_replay_metrics.get(
                    "objective_mean"
                )
                actual_reward = float(
                    reward_replay_metrics.get("objective_mean")
                    if reward_replay_metrics.get("objective_mean") is not None
                    else -2.0
                )
            else:
                actual_reward = float(optimizer_score)
    finally:
        restore_objective_weights(objective_fn, original_objective_weights)

    actual_score = actual_fitness if normalized_score_mode == "fitness" else actual_reward

    robot_json_data["score_mode"] = normalized_score_mode
    robot_json_data["actual_score"] = actual_score
    robot_json_data["actual_reward"] = actual_reward
    robot_json_data["actual_fitness"] = actual_fitness
    robot_json_data["controller_objective"] = controller_objective
    robot_json_data["optimizer_score"] = normalize_optional_float(optimizer_score)
    if replay_metrics:
        robot_json_data["forward_velocity_mean"] = normalize_optional_float(
            replay_metrics.get("forward_velocity_mean")
        )
        robot_json_data["forward_velocity_sum"] = normalize_optional_float(
            replay_metrics.get("forward_velocity_sum")
        )
        robot_json_data["forward_distance"] = normalize_optional_float(
            replay_metrics.get("forward_distance")
        )
        robot_json_data["fitness_scale"] = ROBOMORPH_FORWARD_FITNESS_SCALE
        robot_json_data["fitness_mpc_base_vel_weight"] = (
            FITNESS_MPC_BASE_VEL_WEIGHT if normalized_score_mode == "fitness" else None
        )
        robot_json_data["robogrammar_reward_mean"] = normalize_optional_float(
            replay_metrics.get("robogrammar_reward_mean", replay_metrics.get("objective_mean"))
        )
    robot_json_data["opt_seed"] = int(opt_seed)

    return {
        "success": True,
        "score_mode": normalized_score_mode,
        "actual_score": actual_score,
        "actual_reward": actual_reward,
        "actual_fitness": actual_fitness,
        "error_type": None,
        "error": None,
        "robot_json_data": robot_json_data,
    }


def extract_json_line(stdout_text: str) -> Dict[str, Any]:
    lines = [line.strip() for line in stdout_text.splitlines() if line.strip()]
    for line in reversed(lines):
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Could not find JSON output in subprocess stdout: {stdout_text}")


def run_robogrammar_env_local(
    *,
    script_path: Path,
    repo_root: Path,
    evaluator_python: str,
    rule_sequence: Sequence[int],
    task_name: str,
    grammar_file: str,
    mpc_procs: int,
    timeout_seconds: int,
    opt_seed: int,
    no_noise: bool,
    score_mode: str,
) -> Dict[str, Any]:
    command = [
        evaluator_python,
        str(script_path),
        "evaluate",
        "--rule-sequence-json",
        json.dumps(list(rule_sequence), ensure_ascii=True),
        "--task",
        task_name,
        "--grammar-file",
        grammar_file,
        "--mpc-procs",
        str(mpc_procs),
        "--opt-seed",
        str(opt_seed),
        "--repo-root",
        str(repo_root),
        "--score-mode",
        normalize_score_mode(score_mode),
    ]
    if no_noise:
        command.append("--no-noise")

    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(
            f"RoboGrammar evaluation timed out after {timeout_seconds} seconds for sequence {rule_sequence}"
        ) from exc

    if completed.returncode != 0:
        raise RuntimeError(
            "RoboGrammar evaluator subprocess failed with return code "
            f"{completed.returncode}. stderr: {completed.stderr.strip()}"
        )

    payload = extract_json_line(completed.stdout)
    if not payload.get("success") and payload.get("error_type") == "environment_error":
        raise RuntimeError(payload.get("error", "Unknown evaluator environment error."))

    actual_score = normalize_optional_float(payload.get("actual_score"))
    if actual_score is None:
        raise RuntimeError(f"Evaluator did not return an actual_score. Payload: {payload}")

    robot_json_data = payload.get("robot_json_data", {})
    if payload.get("error_type") and isinstance(robot_json_data, dict):
        robot_json_data.setdefault("error_type", payload.get("error_type"))
    if payload.get("error") and isinstance(robot_json_data, dict):
        robot_json_data.setdefault("error", payload.get("error"))
    return {
        "score_mode": normalize_score_mode(payload.get("score_mode") or score_mode),
        "actual_score": actual_score,
        "actual_reward": normalize_optional_float(payload.get("actual_reward")),
        "actual_fitness": normalize_optional_float(payload.get("actual_fitness")),
        "robot_json_data": robot_json_data,
    }


def build_run_dir(output_root: Path, run_name: str, resume: bool) -> Path:
    base_run_dir = output_root / run_name
    if resume or not base_run_dir.exists():
        return base_run_dir
    allowed_launcher_entries = {"launcher.log", "launcher.pid"}
    unexpected_entries = [entry for entry in base_run_dir.iterdir() if entry.name not in allowed_launcher_entries]
    if not unexpected_entries:
        return base_run_dir
    suffix = time.strftime("%Y%m%d_%H%M%S")
    return output_root / f"{run_name}_{suffix}"


def build_best_design_payload(
    *,
    state: Dict[str, Any],
    config: Dict[str, Any],
    run_dir: Path,
) -> Dict[str, Any]:
    best_robot_json_data = state.get("best_robot_json_data")
    score_mode = normalize_score_mode(config.get("score_mode"))
    best_actual_score = get_actual_score(state, fallback_mode=score_mode)
    best_predicted_score = get_predicted_score(state, fallback_mode=score_mode)
    best_found = bool(
        state.get("best_rule_sequence") is not None
        and (best_robot_json_data or {}).get("valid", False)
        and best_actual_score is not None
    )
    payload: Dict[str, Any] = {
        "updated_at": now_iso(),
        "run_dir": str(run_dir),
        "task": config.get("task"),
        "search_mode": config.get("search_mode"),
        "grammar_file": config.get("grammar_file"),
        "max_iterations": config.get("max_iterations"),
        "population_size": config.get("population_size"),
        "elite_context_k": config.get("elite_context_k"),
        "predictor_mode": config.get("predictor_mode"),
        "score_mode": score_mode,
        "grammar_prompt_mode": normalize_grammar_prompt_mode(config.get("grammar_prompt_mode")),
        "threshold": config.get("threshold"),
        "mpc_procs": config.get("mpc_procs"),
        "best_found": best_found,
        "best_iteration": state.get("best_iteration") if best_found else None,
        "best_generation": state.get("best_generation") if best_found else None,
        "best_candidate_index": state.get("best_candidate_index") if best_found else None,
        "best_actual_score": best_actual_score if best_found else None,
        "best_actual_reward": state.get("best_actual_reward") if best_found else None,
        "best_actual_fitness": state.get("best_actual_fitness") if best_found else None,
        "best_predicted_score": best_predicted_score if best_found else None,
        "best_predicted_reward": state.get("best_predicted_reward") if best_found else None,
        "best_rule_sequence": state.get("best_rule_sequence") if best_found else None,
        "best_robot_json_data": best_robot_json_data if best_found else None,
    }
    if not payload["best_found"]:
        payload["message"] = "No valid evaluated design has improved the best score yet."
    return payload


def run_population_optimizer(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parent
    output_root = Path(args.output_root).expanduser().resolve()
    run_name = args.run_name or f"{args.task.lower()}_population"
    run_dir = build_run_dir(output_root, run_name, args.resume)
    logger = ExperimentLogger(run_dir)

    grammar_path = resolve_repo_path(args.grammar_file, repo_root)
    if not grammar_path.exists():
        raise FileNotFoundError(f"Grammar file not found: {grammar_path}")

    checkpoint = logger.load_checkpoint() if args.resume else None
    checkpoint_state = checkpoint.get("state", {}) if checkpoint else {}
    grammar_text = read_text_file(grammar_path)
    rule_names = extract_rule_names(grammar_text)
    grammar_guidance = build_designer_guidance(repo_root, str(grammar_path), grammar_text)
    predictor_enabled = args.predictor_mode == "on"
    score_mode = normalize_score_mode(args.score_mode)
    grammar_prompt_mode = normalize_grammar_prompt_mode(args.grammar_prompt_mode)

    llm = LLMInterface(
        base_url=args.llm_base_url,
        api_key=args.api_key,
        designer_model=args.designer_model,
        predictor_model=args.predictor_model,
        request_timeout=args.llm_timeout_seconds,
        http_retries=args.http_retries,
        json_retries=args.json_retries,
        designer_temperature=args.designer_temperature,
        predictor_temperature=args.predictor_temperature,
        designer_history=None,
        min_request_interval_seconds=args.llm_min_request_interval_seconds,
        retry_base_delay_seconds=args.llm_retry_base_delay_seconds,
        retry_max_delay_seconds=args.llm_retry_max_delay_seconds,
        llm_thinking_mode=args.llm_thinking_mode,
        designer_max_tokens=args.designer_max_tokens,
        predictor_max_tokens=args.predictor_max_tokens,
        designer_history_max_messages=args.designer_history_max_messages,
    )

    config = {
        "task": args.task,
        "search_mode": args.search_mode,
        "grammar_file": str(grammar_path),
        "mpc_procs": args.mpc_procs,
        "predictor_mode": args.predictor_mode,
        "score_mode": score_mode,
        "grammar_prompt_mode": grammar_prompt_mode,
        "threshold": args.threshold,
        "max_iterations": args.max_iterations,
        "population_size": args.population_size,
        "elite_context_k": args.elite_context_k,
        "local_completion_beam_width": args.local_completion_beam_width,
        "local_completion_max_extra_steps": args.local_completion_max_extra_steps,
        "local_completion_max_actions_per_state": args.local_completion_max_actions_per_state,
    }
    saved_config = checkpoint_state.get("config", {})
    if saved_config and saved_config != config:
        logger.warning(
            "Checkpoint config differs from current CLI args. Saved=%s Current=%s",
            saved_config,
            config,
        )

    state = {
        "next_generation": int(checkpoint_state.get("next_generation", 0)),
        "next_candidate_index": int(checkpoint_state.get("next_candidate_index", 0)),
        "next_iteration": int(checkpoint_state.get("next_iteration", 0)),
        "predictor_cache": (
            {
                str(key): normalize_optional_float(value)
                for key, value in (checkpoint_state.get("predictor_cache") or {}).items()
                if normalize_optional_float(value) is not None
            }
            if predictor_enabled
            else {}
        ),
        "best_actual_score": normalize_optional_float(
            checkpoint_state.get("best_actual_score", checkpoint_state.get("best_actual_reward"))
        ),
        "best_actual_reward": normalize_optional_float(checkpoint_state.get("best_actual_reward")),
        "best_actual_fitness": normalize_optional_float(checkpoint_state.get("best_actual_fitness")),
        "best_predicted_score": normalize_optional_float(
            checkpoint_state.get("best_predicted_score", checkpoint_state.get("best_predicted_reward"))
        ),
        "best_predicted_reward": normalize_optional_float(checkpoint_state.get("best_predicted_reward")),
        "best_rule_sequence": checkpoint_state.get("best_rule_sequence"),
        "best_iteration": checkpoint_state.get("best_iteration"),
        "best_generation": checkpoint_state.get("best_generation"),
        "best_candidate_index": checkpoint_state.get("best_candidate_index"),
        "best_robot_json_data": checkpoint_state.get("best_robot_json_data"),
        "elite_archive": [
            copy.deepcopy(entry)
            for entry in (checkpoint_state.get("elite_archive") or [])
            if isinstance(entry, dict)
        ],
        "generation_buffer": [
            copy.deepcopy(entry)
            for entry in (checkpoint_state.get("generation_buffer") or [])
            if isinstance(entry, dict)
        ],
        "active_generation_context": copy.deepcopy(
            checkpoint_state.get("active_generation_context") or []
        ),
        "active_generation_best": copy.deepcopy(checkpoint_state.get("active_generation_best")),
        "config": config,
    }
    if "best_actual_score" not in checkpoint_state:
        state["best_actual_score"] = (
            state["best_actual_fitness"] if score_mode == "fitness" else state["best_actual_reward"]
        )
    checkpoint_score_mode = normalize_score_mode((checkpoint_state.get("config") or {}).get("score_mode"))
    if predictor_enabled and checkpoint_state and checkpoint_score_mode != score_mode:
        state["predictor_cache"] = {}
    if state["best_robot_json_data"] and not state["best_robot_json_data"].get("valid", False):
        state["best_actual_reward"] = None
        state["best_actual_fitness"] = None
        state["best_actual_score"] = None
        state["best_predicted_reward"] = None
        state["best_predicted_score"] = None
        state["best_rule_sequence"] = None
        state["best_iteration"] = None
        state["best_generation"] = None
        state["best_candidate_index"] = None
        state["best_robot_json_data"] = None

    if predictor_enabled:
        historical_predictor_cache = load_predictor_cache_from_jsonl(
            logger.jsonl_path,
            score_mode=score_mode,
        )
        for cache_key, predicted_score in historical_predictor_cache.items():
            state["predictor_cache"].setdefault(cache_key, predicted_score)

    logger.info("Run directory: %s", run_dir)
    logger.info(
        "Starting population optimization at generation %s/%s for task=%s grammar=%s population_size=%s elite_context_k=%s predictor_mode=%s score_mode=%s threshold=%.4f",
        state["next_generation"],
        args.max_iterations,
        args.task,
        grammar_path,
        args.population_size,
        args.elite_context_k,
        args.predictor_mode,
        score_mode,
        args.threshold,
    )
    logger.save_best_design(
        build_best_design_payload(
            state=state,
            config=state["config"],
            run_dir=run_dir,
        )
    )
    logger.save_elite_archive(
        state["elite_archive"],
        prompt_text=build_elite_context_text(state["elite_archive"], rule_names=rule_names),
    )

    for generation in range(state["next_generation"], args.max_iterations):
        if state["next_candidate_index"] == 0:
            state["generation_buffer"] = []
            state["active_generation_context"] = copy.deepcopy(state["elite_archive"])
            state["active_generation_best"] = build_best_design_prompt_entry(state)
            logger.info(
                "Generation %s uses %s archived elite examples.",
                generation,
                len(state["active_generation_context"]),
            )

        generation_seen_sequences: List[List[int]] = []
        for buffered in state["generation_buffer"]:
            sequence = buffered.get("rule_sequence")
            if isinstance(sequence, list):
                generation_seen_sequences.append(list(sequence))

        for candidate_index in range(state["next_candidate_index"], args.population_size):
            record: Dict[str, Any] = {
                "timestamp": now_iso(),
                "iteration": state["next_iteration"],
                "generation": generation,
                "candidate_index": candidate_index,
                "score_mode": score_mode,
                "status": "started",
                "llm_reasoning": None,
                "designer_rule_sequence": None,
                "rule_sequence": None,
                "rule_sequence_source": None,
                "predicted_score": None,
                "predicted_reward": None,
                "actual_score": None,
                "actual_reward": None,
                "actual_fitness": None,
                "structural_score": None,
                "feedback_given": None,
                "robot_json_data": None,
                "error": None,
            }

            try:
                messages = build_population_designer_messages(
                    task_name=args.task,
                    grammar_text=grammar_text,
                    max_rule_seq_len=args.max_rule_seq_len,
                    score_mode=score_mode,
                    grammar_prompt_mode=grammar_prompt_mode,
                    predictor_mode=args.predictor_mode,
                    threshold=args.threshold,
                    generation=generation,
                    candidate_index=candidate_index,
                    population_size=args.population_size,
                    elite_archive=state["active_generation_context"],
                    best_design=state["active_generation_best"],
                    grammar_guidance=grammar_guidance,
                    generation_seen_sequences=generation_seen_sequences,
                )
                proposal = llm.generate_design_from_messages(messages)
                designer_rule_sequence = list(proposal.rule_sequence)
                repair_result = locally_repair_and_complete_rule_sequence(
                    repo_root=repo_root,
                    grammar_file=str(grammar_path),
                    proposed_rule_sequence=designer_rule_sequence,
                    max_total_steps=args.max_rule_seq_len,
                    beam_width=args.local_completion_beam_width,
                    max_extra_steps=args.local_completion_max_extra_steps,
                    max_actions_per_state=args.local_completion_max_actions_per_state,
                )
                rule_sequence = list(repair_result["rule_sequence"])
                analysis = dict(repair_result["analysis"])
                analysis_robot_json = dict(analysis.get("robot_json_data") or {})
                analysis_robot_json.setdefault("task", args.task)
                analysis_robot_json["designer_rule_sequence"] = designer_rule_sequence
                analysis_robot_json["rule_sequence_source"] = repair_result["source"]
                analysis_robot_json["salvaged_prefix_length"] = repair_result["salvaged_prefix_length"]
                analysis["robot_json_data"] = analysis_robot_json

                record["llm_reasoning"] = proposal.reasoning
                record["designer_rule_sequence"] = designer_rule_sequence
                record["rule_sequence"] = rule_sequence
                record["rule_sequence_source"] = repair_result["source"]

                if not analysis["ok"]:
                    structural_score = normalize_optional_float(
                        (analysis["robot_json_data"] or {}).get("structural_score")
                    )
                    feedback = generate_feedback(
                        iteration=record["iteration"],
                        rule_sequence=rule_sequence,
                        score_mode=score_mode,
                        predicted_score=None,
                        threshold=args.threshold,
                        actual_score=None,
                        previous_actual_score=state["best_actual_score"],
                        robot_json_data=analysis["robot_json_data"],
                        invalid_before_prediction=True,
                        structural_score=structural_score,
                        previous_structural_score=None,
                    )
                    record["status"] = "precheck_invalid"
                    record["robot_json_data"] = analysis["robot_json_data"]
                    record["structural_score"] = structural_score
                    record["feedback_given"] = feedback
                    record["error"] = analysis["error"]
                    logger.warning(
                        "Generation %s candidate %s precheck rejected design: %s",
                        generation,
                        candidate_index,
                        analysis["error"],
                    )
                else:
                    predicted_score = None
                    if predictor_enabled:
                        cache_key = make_rule_sequence_cache_key(rule_sequence)
                        predicted_score = normalize_optional_float(state["predictor_cache"].get(cache_key))
                        if predicted_score is None:
                            predicted_score = llm.predict_score(
                                rule_sequence,
                                task_name=args.task,
                                score_mode=score_mode,
                            )
                            state["predictor_cache"][cache_key] = predicted_score
                        else:
                            logger.info(
                                "Generation %s candidate %s reused cached predictor score %.4f for sequence %s",
                                generation,
                                candidate_index,
                                predicted_score,
                                rule_sequence,
                            )
                    record["predicted_score"] = predicted_score
                    record["predicted_reward"] = predicted_score if score_mode == "reward" else None

                    if predictor_enabled and predicted_score is not None and predicted_score < args.threshold:
                        feedback = generate_feedback(
                            iteration=record["iteration"],
                            rule_sequence=rule_sequence,
                            score_mode=score_mode,
                            predicted_score=predicted_score,
                            threshold=args.threshold,
                            actual_score=None,
                            previous_actual_score=state["best_actual_score"],
                            robot_json_data=None,
                            pruned=True,
                        )
                        record["status"] = "pruned"
                        record["feedback_given"] = feedback
                    else:
                        opt_seed = int(args.seed + record["iteration"])
                        metrics = run_robogrammar_env_local(
                            script_path=Path(__file__).resolve(),
                            repo_root=repo_root,
                            evaluator_python=args.evaluator_python,
                            rule_sequence=rule_sequence,
                            task_name=args.task,
                            grammar_file=str(grammar_path),
                            mpc_procs=args.mpc_procs,
                            timeout_seconds=args.simulation_timeout_seconds,
                            opt_seed=opt_seed,
                            no_noise=args.no_noise,
                            score_mode=score_mode,
                        )
                        actual_score = normalize_optional_float(metrics.get("actual_score"))
                        actual_reward = normalize_optional_float(metrics.get("actual_reward"))
                        actual_fitness = normalize_optional_float(metrics.get("actual_fitness"))
                        robot_json_data = metrics["robot_json_data"]
                        structural_score = normalize_optional_float(robot_json_data.get("structural_score"))
                        feedback = generate_feedback(
                            iteration=record["iteration"],
                            rule_sequence=rule_sequence,
                            score_mode=score_mode,
                            predicted_score=predicted_score,
                            threshold=args.threshold,
                            actual_score=actual_score,
                            previous_actual_score=state["best_actual_score"],
                            robot_json_data=robot_json_data,
                            structural_score=structural_score,
                            previous_structural_score=None,
                        )
                        record["status"] = "evaluated" if robot_json_data.get("valid", True) else "evaluated_invalid"
                        record["actual_score"] = actual_score
                        record["actual_reward"] = actual_reward
                        record["actual_fitness"] = actual_fitness
                        record["structural_score"] = structural_score
                        record["robot_json_data"] = robot_json_data
                        record["feedback_given"] = feedback

                        if robot_json_data.get("valid", True):
                            if (
                                state["best_actual_score"] is None
                                or (actual_score is not None and actual_score > state["best_actual_score"])
                            ):
                                state["best_actual_score"] = actual_score
                                state["best_actual_reward"] = actual_reward
                                state["best_actual_fitness"] = actual_fitness
                                state["best_predicted_score"] = predicted_score
                                state["best_predicted_reward"] = predicted_score if score_mode == "reward" else None
                                state["best_rule_sequence"] = rule_sequence
                                state["best_iteration"] = record["iteration"]
                                state["best_generation"] = generation
                                state["best_candidate_index"] = candidate_index
                                state["best_robot_json_data"] = robot_json_data
                                logger.info(
                                    "New best design at generation %s candidate %s with %s=%.4f",
                                    generation,
                                    candidate_index,
                                    actual_score_label(score_mode).replace(" ", "_"),
                                    actual_score,
                                )
                        else:
                            logger.info(
                                "Generation %s candidate %s remained invalid after evaluation.",
                                generation,
                                candidate_index,
                            )
            except (LLMInterfaceError, TimeoutError, RuntimeError, ValueError, FileNotFoundError) as exc:
                error_message = str(exc)
                feedback = generate_feedback(
                    iteration=record["iteration"],
                    rule_sequence=record.get("rule_sequence") or [],
                    score_mode=score_mode,
                    predicted_score=get_predicted_score(record, fallback_mode=score_mode),
                    threshold=args.threshold,
                    actual_score=get_actual_score(record, fallback_mode=score_mode),
                    previous_actual_score=state["best_actual_score"],
                    robot_json_data=record.get("robot_json_data"),
                    error_message=error_message,
                )
                record["status"] = "error"
                record["feedback_given"] = feedback
                record["error"] = error_message
                logger.error(
                    "Generation %s candidate %s failed: %s",
                    generation,
                    candidate_index,
                    error_message,
                )

            if isinstance(record.get("rule_sequence"), list):
                generation_seen_sequences.append(list(record["rule_sequence"]))

            state["generation_buffer"].append(copy.deepcopy(record))
            logger.log_iteration(record)
            state["next_iteration"] = int(state["next_iteration"]) + 1
            state["next_candidate_index"] = candidate_index + 1
            logger.save_checkpoint([], state=state)
            logger.save_best_design(
                build_best_design_payload(
                    state=state,
                    config=state["config"],
                    run_dir=run_dir,
                )
            )

        new_archive_entries = [
            make_elite_archive_entry(record) for record in state["generation_buffer"]
        ]
        state["elite_archive"] = merge_elite_archive(
            state["elite_archive"],
            new_archive_entries,
            elite_k=args.elite_context_k,
        )
        state["generation_buffer"] = []
        state["active_generation_context"] = []
        state["active_generation_best"] = build_best_design_prompt_entry(state)
        state["next_generation"] = generation + 1
        state["next_candidate_index"] = 0
        logger.save_elite_archive(
            state["elite_archive"],
            prompt_text=build_elite_context_text(state["elite_archive"], rule_names=rule_names),
        )
        logger.save_checkpoint([], state=state)
        logger.save_best_design(
            build_best_design_payload(
                state=state,
                config=state["config"],
                run_dir=run_dir,
            )
        )

    logger.info(
        "Population optimization complete. Best %s=%s best rule sequence=%s",
        actual_score_label(score_mode),
        state["best_actual_score"],
        state["best_rule_sequence"],
    )
    return 0


def run_optimizer(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parent
    output_root = Path(args.output_root).expanduser().resolve()
    run_name = args.run_name or f"{args.task.lower()}_react"
    run_dir = build_run_dir(output_root, run_name, args.resume)
    logger = ExperimentLogger(run_dir)

    grammar_path = resolve_repo_path(args.grammar_file, repo_root)
    if not grammar_path.exists():
        raise FileNotFoundError(f"Grammar file not found: {grammar_path}")

    checkpoint = logger.load_checkpoint() if args.resume else None
    checkpoint_state = checkpoint.get("state", {}) if checkpoint else {}
    designer_history = checkpoint.get("designer_history") if checkpoint else None
    predictor_enabled = args.predictor_mode == "on"
    score_mode = normalize_score_mode(args.score_mode)
    grammar_prompt_mode = normalize_grammar_prompt_mode(args.grammar_prompt_mode)

    llm = LLMInterface(
        base_url=args.llm_base_url,
        api_key=args.api_key,
        designer_model=args.designer_model,
        predictor_model=args.predictor_model,
        request_timeout=args.llm_timeout_seconds,
        http_retries=args.http_retries,
        json_retries=args.json_retries,
        designer_temperature=args.designer_temperature,
        predictor_temperature=args.predictor_temperature,
        designer_history=designer_history,
        min_request_interval_seconds=args.llm_min_request_interval_seconds,
        retry_base_delay_seconds=args.llm_retry_base_delay_seconds,
        retry_max_delay_seconds=args.llm_retry_max_delay_seconds,
        llm_thinking_mode=args.llm_thinking_mode,
        designer_max_tokens=args.designer_max_tokens,
        predictor_max_tokens=args.predictor_max_tokens,
        designer_history_max_messages=args.designer_history_max_messages,
    )

    if checkpoint_state:
        saved_config = checkpoint_state.get("config", {})
        current_config = {
            "task": args.task,
            "search_mode": args.search_mode,
            "grammar_file": str(grammar_path),
            "mpc_procs": args.mpc_procs,
            "predictor_mode": args.predictor_mode,
            "score_mode": score_mode,
            "grammar_prompt_mode": grammar_prompt_mode,
            "threshold": args.threshold,
            "max_iterations": args.max_iterations,
            "population_size": args.population_size,
            "elite_context_k": args.elite_context_k,
            "local_completion_beam_width": args.local_completion_beam_width,
            "local_completion_max_extra_steps": args.local_completion_max_extra_steps,
            "local_completion_max_actions_per_state": args.local_completion_max_actions_per_state,
        }
        if saved_config and saved_config != current_config:
            logger.warning(
                "Checkpoint config differs from current CLI args. Saved=%s Current=%s",
                saved_config,
                current_config,
            )

    if not designer_history:
        grammar_text = read_text_file(grammar_path)
        grammar_guidance = build_designer_guidance(repo_root, str(grammar_path), grammar_text)
        llm.initialize_designer(
            task_name=args.task,
            grammar_text=grammar_text,
            max_rule_seq_len=args.max_rule_seq_len,
            score_mode=score_mode,
            grammar_prompt_mode=grammar_prompt_mode,
            predictor_mode=args.predictor_mode,
            threshold=args.threshold,
            grammar_guidance=grammar_guidance,
        )

    state = {
        "next_iteration": int(checkpoint_state.get("next_iteration", 0)),
        "previous_actual_reward": normalize_optional_float(checkpoint_state.get("previous_actual_reward")),
        "previous_actual_fitness": normalize_optional_float(checkpoint_state.get("previous_actual_fitness")),
        "previous_actual_score": normalize_optional_float(
            checkpoint_state.get("previous_actual_score", checkpoint_state.get("previous_actual_reward"))
        ),
        "previous_structural_score": normalize_optional_float(
            checkpoint_state.get("previous_structural_score")
        ),
        "predictor_cache": (
            {
                str(key): normalize_optional_float(value)
                for key, value in (checkpoint_state.get("predictor_cache") or {}).items()
                if normalize_optional_float(value) is not None
            }
            if predictor_enabled
            else {}
        ),
        "previous_rule_sequence": checkpoint_state.get("previous_rule_sequence"),
        "best_actual_score": normalize_optional_float(
            checkpoint_state.get("best_actual_score", checkpoint_state.get("best_actual_reward"))
        ),
        "best_actual_reward": normalize_optional_float(checkpoint_state.get("best_actual_reward")),
        "best_actual_fitness": normalize_optional_float(checkpoint_state.get("best_actual_fitness")),
        "best_predicted_score": normalize_optional_float(
            checkpoint_state.get("best_predicted_score", checkpoint_state.get("best_predicted_reward"))
        ),
        "best_predicted_reward": normalize_optional_float(checkpoint_state.get("best_predicted_reward")),
        "best_rule_sequence": checkpoint_state.get("best_rule_sequence"),
        "best_iteration": checkpoint_state.get("best_iteration"),
        "best_generation": checkpoint_state.get("best_generation"),
        "best_candidate_index": checkpoint_state.get("best_candidate_index"),
        "best_robot_json_data": checkpoint_state.get("best_robot_json_data"),
        "last_feedback": checkpoint_state.get("last_feedback"),
        "config": {
            "task": args.task,
            "search_mode": args.search_mode,
            "grammar_file": str(grammar_path),
            "mpc_procs": args.mpc_procs,
            "predictor_mode": args.predictor_mode,
            "score_mode": score_mode,
            "grammar_prompt_mode": grammar_prompt_mode,
            "threshold": args.threshold,
            "max_iterations": args.max_iterations,
            "population_size": args.population_size,
            "elite_context_k": args.elite_context_k,
            "local_completion_beam_width": args.local_completion_beam_width,
            "local_completion_max_extra_steps": args.local_completion_max_extra_steps,
            "local_completion_max_actions_per_state": args.local_completion_max_actions_per_state,
        },
    }
    if "previous_actual_score" not in checkpoint_state:
        state["previous_actual_score"] = (
            state["previous_actual_fitness"] if score_mode == "fitness" else state["previous_actual_reward"]
        )
    if "best_actual_score" not in checkpoint_state:
        state["best_actual_score"] = (
            state["best_actual_fitness"] if score_mode == "fitness" else state["best_actual_reward"]
        )
    checkpoint_score_mode = normalize_score_mode((checkpoint_state.get("config") or {}).get("score_mode"))
    if predictor_enabled and checkpoint_state and checkpoint_score_mode != score_mode:
        state["predictor_cache"] = {}
    if state["best_robot_json_data"] and not state["best_robot_json_data"].get("valid", False):
        state["best_actual_reward"] = None
        state["best_actual_fitness"] = None
        state["best_actual_score"] = None
        state["best_predicted_reward"] = None
        state["best_predicted_score"] = None
        state["best_rule_sequence"] = None
        state["best_iteration"] = None
        state["best_generation"] = None
        state["best_candidate_index"] = None
        state["best_robot_json_data"] = None
    if predictor_enabled:
        historical_predictor_cache = load_predictor_cache_from_jsonl(
            logger.jsonl_path,
            score_mode=score_mode,
        )
        for cache_key, predicted_score in historical_predictor_cache.items():
            state["predictor_cache"].setdefault(cache_key, predicted_score)

    logger.info("Run directory: %s", run_dir)
    logger.info(
        "Starting optimization at iteration %s/%s for task=%s grammar=%s predictor_mode=%s score_mode=%s threshold=%.4f",
        state["next_iteration"],
        args.max_iterations,
        args.task,
        grammar_path,
        args.predictor_mode,
        score_mode,
        args.threshold,
    )
    logger.save_best_design(
        build_best_design_payload(
            state=state,
            config=state["config"],
            run_dir=run_dir,
        )
    )

    stop_after_iteration = False
    for iteration in range(state["next_iteration"], args.max_iterations):
        record: Dict[str, Any] = {
            "timestamp": now_iso(),
            "iteration": iteration,
            "score_mode": score_mode,
            "status": "started",
            "llm_reasoning": None,
            "designer_rule_sequence": None,
            "rule_sequence": None,
            "rule_sequence_source": None,
            "predicted_score": None,
            "predicted_reward": None,
            "actual_score": None,
            "actual_reward": None,
            "actual_fitness": None,
            "structural_score": None,
            "feedback_given": None,
            "robot_json_data": None,
            "error": None,
        }

        try:
            proposal = llm.generate_design()
            designer_rule_sequence = list(proposal.rule_sequence)
            repair_result = locally_repair_and_complete_rule_sequence(
                repo_root=repo_root,
                grammar_file=str(grammar_path),
                proposed_rule_sequence=designer_rule_sequence,
                max_total_steps=args.max_rule_seq_len,
                beam_width=args.local_completion_beam_width,
                max_extra_steps=args.local_completion_max_extra_steps,
                max_actions_per_state=args.local_completion_max_actions_per_state,
            )
            rule_sequence = list(repair_result["rule_sequence"])
            analysis = dict(repair_result["analysis"])
            analysis_robot_json = dict(analysis.get("robot_json_data") or {})
            analysis_robot_json.setdefault("task", args.task)
            analysis_robot_json["designer_rule_sequence"] = designer_rule_sequence
            analysis_robot_json["rule_sequence_source"] = repair_result["source"]
            analysis_robot_json["salvaged_prefix_length"] = repair_result["salvaged_prefix_length"]
            analysis["robot_json_data"] = analysis_robot_json

            record["llm_reasoning"] = proposal.reasoning
            record["designer_rule_sequence"] = designer_rule_sequence
            record["rule_sequence"] = rule_sequence
            record["rule_sequence_source"] = repair_result["source"]

            if not analysis["ok"]:
                structural_score = normalize_optional_float(
                    (analysis["robot_json_data"] or {}).get("structural_score")
                )
                feedback = generate_feedback(
                    iteration=iteration,
                    rule_sequence=rule_sequence,
                    score_mode=score_mode,
                    predicted_score=None,
                    threshold=args.threshold,
                    actual_score=None,
                    previous_actual_score=state["previous_actual_score"],
                    robot_json_data=analysis["robot_json_data"],
                    invalid_before_prediction=True,
                    structural_score=structural_score,
                    previous_structural_score=state["previous_structural_score"],
                )
                llm.append_feedback(feedback)
                record["status"] = "precheck_invalid"
                record["robot_json_data"] = analysis["robot_json_data"]
                record["structural_score"] = structural_score
                record["feedback_given"] = feedback
                record["error"] = analysis["error"]
                state["last_feedback"] = feedback
                state["previous_structural_score"] = structural_score
                logger.warning("Iteration %s precheck rejected design: %s", iteration, analysis["error"])
            else:
                predicted_score = None
                if predictor_enabled:
                    cache_key = make_rule_sequence_cache_key(rule_sequence)
                    predicted_score = normalize_optional_float(state["predictor_cache"].get(cache_key))
                    if predicted_score is None:
                        predicted_score = llm.predict_score(
                            rule_sequence,
                            task_name=args.task,
                            score_mode=score_mode,
                        )
                        state["predictor_cache"][cache_key] = predicted_score
                    else:
                        logger.info(
                            "Iteration %s reused cached predictor score %.4f for sequence %s",
                            iteration,
                            predicted_score,
                            rule_sequence,
                        )
                record["predicted_score"] = predicted_score
                record["predicted_reward"] = predicted_score if score_mode == "reward" else None

                if predictor_enabled and predicted_score is not None and predicted_score < args.threshold:
                    feedback = generate_feedback(
                        iteration=iteration,
                        rule_sequence=rule_sequence,
                        score_mode=score_mode,
                        predicted_score=predicted_score,
                        threshold=args.threshold,
                        actual_score=None,
                        previous_actual_score=state["previous_actual_score"],
                        robot_json_data=None,
                        pruned=True,
                    )
                    llm.append_feedback(feedback)
                    record["status"] = "pruned"
                    record["feedback_given"] = feedback
                else:
                    opt_seed = int(args.seed + iteration)
                    metrics = run_robogrammar_env_local(
                        script_path=Path(__file__).resolve(),
                        repo_root=repo_root,
                        evaluator_python=args.evaluator_python,
                        rule_sequence=rule_sequence,
                        task_name=args.task,
                        grammar_file=str(grammar_path),
                        mpc_procs=args.mpc_procs,
                        timeout_seconds=args.simulation_timeout_seconds,
                        opt_seed=opt_seed,
                        no_noise=args.no_noise,
                        score_mode=score_mode,
                    )
                    actual_score = normalize_optional_float(metrics.get("actual_score"))
                    actual_reward = normalize_optional_float(metrics.get("actual_reward"))
                    actual_fitness = normalize_optional_float(metrics.get("actual_fitness"))
                    robot_json_data = metrics["robot_json_data"]
                    structural_score = normalize_optional_float(robot_json_data.get("structural_score"))
                    feedback = generate_feedback(
                        iteration=iteration,
                        rule_sequence=rule_sequence,
                        score_mode=score_mode,
                        predicted_score=predicted_score,
                        threshold=args.threshold,
                        actual_score=actual_score,
                        previous_actual_score=state["previous_actual_score"],
                        robot_json_data=robot_json_data,
                        structural_score=structural_score,
                        previous_structural_score=state["previous_structural_score"],
                    )
                    llm.append_feedback(feedback)

                    record["status"] = "evaluated" if robot_json_data.get("valid", True) else "evaluated_invalid"
                    record["actual_score"] = actual_score
                    record["actual_reward"] = actual_reward
                    record["actual_fitness"] = actual_fitness
                    record["structural_score"] = structural_score
                    record["robot_json_data"] = robot_json_data
                    record["feedback_given"] = feedback

                    if robot_json_data.get("valid", True):
                        state["previous_actual_score"] = actual_score
                        state["previous_actual_reward"] = actual_reward
                        state["previous_actual_fitness"] = actual_fitness
                        state["previous_structural_score"] = None
                        state["previous_rule_sequence"] = rule_sequence
                        if (
                            state["best_actual_score"] is None
                            or (actual_score is not None and actual_score > state["best_actual_score"])
                        ):
                            state["best_actual_score"] = actual_score
                            state["best_actual_reward"] = actual_reward
                            state["best_actual_fitness"] = actual_fitness
                            state["best_predicted_score"] = predicted_score
                            state["best_predicted_reward"] = predicted_score if score_mode == "reward" else None
                            state["best_rule_sequence"] = rule_sequence
                            state["best_iteration"] = iteration
                            state["best_generation"] = iteration
                            state["best_candidate_index"] = 0
                            state["best_robot_json_data"] = robot_json_data
                            logger.info(
                                "New best design at iteration %s with %s=%.4f",
                                iteration,
                                actual_score_label(score_mode).replace(" ", "_"),
                                actual_score,
                            )
                    else:
                        state["previous_structural_score"] = structural_score

            state["last_feedback"] = record["feedback_given"]
        except (LLMInterfaceError, TimeoutError, RuntimeError, ValueError, FileNotFoundError) as exc:
            error_message = str(exc)
            feedback = generate_feedback(
                iteration=iteration,
                rule_sequence=record.get("rule_sequence") or [],
                score_mode=score_mode,
                predicted_score=get_predicted_score(record, fallback_mode=score_mode),
                threshold=args.threshold,
                actual_score=get_actual_score(record, fallback_mode=score_mode),
                previous_actual_score=state["previous_actual_score"],
                robot_json_data=record.get("robot_json_data"),
                error_message=error_message,
            )
            llm.append_feedback(feedback)
            record["status"] = "error"
            record["feedback_given"] = feedback
            record["error"] = error_message
            state["last_feedback"] = feedback
            logger.error("Iteration %s failed: %s", iteration, error_message)
            if is_transient_llm_error_message(error_message):
                stop_after_iteration = True
                logger.warning(
                    "Stopping after iteration %s due to a transient LLM/API error. "
                    "Re-run later and the checkpoint will resume from the same iteration.",
                    iteration,
                )

        logger.log_iteration(record)
        state["next_iteration"] = iteration if stop_after_iteration else iteration + 1
        logger.save_checkpoint(llm.designer_history, state=state)
        logger.save_best_design(
            build_best_design_payload(
                state=state,
                config=state["config"],
                run_dir=run_dir,
            )
        )
        if stop_after_iteration:
            break

    logger.info(
        "Optimization complete. Best %s=%s best rule sequence=%s",
        actual_score_label(score_mode),
        state["best_actual_score"],
        state["best_rule_sequence"],
    )
    return 0


def run_evaluate_subcommand(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo_root).expanduser().resolve()
    score_mode = normalize_score_mode(args.score_mode)

    try:
        rule_sequence = validate_rule_sequence(json.loads(args.rule_sequence_json))
    except Exception as exc:
        payload = {
            "success": True,
            "score_mode": score_mode,
            "actual_score": -2.0,
            "actual_reward": -2.0,
            "actual_fitness": -2.0,
            "error_type": "invalid_rule_sequence",
            "error": f"Invalid --rule-sequence-json: {exc}",
            "robot_json_data": {
                "valid": False,
                "rule_sequence": args.rule_sequence_json,
                "score_mode": score_mode,
                "actual_score": -2.0,
                "actual_reward": -2.0,
                "actual_fitness": -2.0,
            },
        }
        print(json.dumps(payload, ensure_ascii=True))
        return 0

    try:
        payload = evaluate_rule_sequence_locally(
            repo_root=repo_root,
            rule_sequence=rule_sequence,
            task_name=args.task,
            grammar_file=args.grammar_file,
            mpc_procs=args.mpc_procs,
            opt_seed=args.opt_seed,
            no_noise=args.no_noise,
            score_mode=score_mode,
        )
    except Exception as exc:
        payload = {
            "success": False,
            "score_mode": score_mode,
            "actual_score": None,
            "actual_reward": None,
            "actual_fitness": None,
            "error_type": "environment_error",
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "robot_json_data": {
                "valid": False,
                "rule_sequence": rule_sequence,
                "score_mode": score_mode,
            },
        }

    print(json.dumps(json_safe(payload), ensure_ascii=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LLM-driven ReAct optimizer for RoboGrammar.",
    )
    subparsers = parser.add_subparsers(dest="command")

    optimize_parser = subparsers.add_parser("optimize", help="Run the optimization loop.")
    optimize_parser.add_argument("--task", default=DEFAULT_TASK, help="RoboGrammar task class name.")
    optimize_parser.add_argument(
        "--grammar-file",
        default=DEFAULT_GRAMMAR_FILE,
        help="Path to the RoboGrammar .dot file.",
    )
    optimize_parser.add_argument(
        "--max-iterations",
        type=int,
        default=DEFAULT_MAX_ITERATIONS,
        help="Maximum number of search generations in population mode, or ReAct iterations in legacy react mode.",
    )
    optimize_parser.add_argument(
        "--search-mode",
        choices=["population", "react"],
        default=os.environ.get("LLM_OPTIMIZER_SEARCH_MODE", DEFAULT_SEARCH_MODE),
        help="Search strategy. 'population' uses a RoboMorph-style population + elite archive loop; 'react' keeps the legacy single-design loop.",
    )
    optimize_parser.add_argument(
        "--population-size",
        type=int,
        default=int(os.environ.get("LLM_OPTIMIZER_POPULATION_SIZE", str(DEFAULT_POPULATION_SIZE))),
        help="Number of candidate rule sequences generated per generation in population mode.",
    )
    optimize_parser.add_argument(
        "--elite-context-k",
        type=int,
        default=int(os.environ.get("LLM_OPTIMIZER_ELITE_CONTEXT_K", str(DEFAULT_ELITE_CONTEXT_K))),
        help="How many top validated designs to preserve as few-shot elite context for later generations.",
    )
    optimize_parser.add_argument(
        "--predictor-mode",
        choices=["on", "off"],
        default=os.environ.get("LLM_OPTIMIZER_PREDICTOR_MODE", DEFAULT_PREDICTOR_MODE),
        help="Whether to use the predictor gate before simulation. 'off' simulates every structurally valid design.",
    )
    optimize_parser.add_argument(
        "--score-mode",
        choices=["reward", "fitness"],
        default=os.environ.get("LLM_OPTIMIZER_SCORE_MODE", DEFAULT_SCORE_MODE),
        help="Optimization score. 'reward' uses the RoboGrammar MPC objective; 'fitness' uses RoboMorph-style scaled forward velocity.",
    )
    optimize_parser.add_argument(
        "--grammar-prompt-mode",
        choices=["full", "compact"],
        default=os.environ.get("LLM_OPTIMIZER_GRAMMAR_PROMPT_MODE", DEFAULT_GRAMMAR_PROMPT_MODE),
        help="Grammar detail sent to the Designer LLM. 'full' includes the full .dot grammar; 'compact' uses the compressed summary.",
    )
    optimize_parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Predictor pruning threshold used when --predictor-mode=on.",
    )
    optimize_parser.add_argument(
        "--mpc-procs",
        type=int,
        default=DEFAULT_MPC_PROCS,
        help="Number of MPC worker processes/threads.",
    )
    optimize_parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base seed used to derive deterministic evaluation seeds per iteration.",
    )
    optimize_parser.add_argument(
        "--max-rule-seq-len",
        type=int,
        default=64,
        help="Prompt hint for the maximum rule sequence length.",
    )
    optimize_parser.add_argument(
        "--local-completion-beam-width",
        type=int,
        default=int(
            os.environ.get(
                "LOCAL_COMPLETION_BEAM_WIDTH",
                str(DEFAULT_LOCAL_COMPLETION_BEAM_WIDTH),
            )
        ),
        help="Beam width for the local legal-action completion/repair search.",
    )
    optimize_parser.add_argument(
        "--local-completion-max-extra-steps",
        type=int,
        default=int(
            os.environ.get(
                "LOCAL_COMPLETION_MAX_EXTRA_STEPS",
                str(DEFAULT_LOCAL_COMPLETION_MAX_EXTRA_STEPS),
            )
        ),
        help="Maximum number of local completion steps added after the legal prefix.",
    )
    optimize_parser.add_argument(
        "--local-completion-max-actions-per-state",
        type=int,
        default=int(
            os.environ.get(
                "LOCAL_COMPLETION_MAX_ACTIONS_PER_STATE",
                str(DEFAULT_LOCAL_COMPLETION_MAX_ACTIONS_PER_STATE),
            )
        ),
        help="Maximum number of candidate legal actions expanded per beam state.",
    )
    optimize_parser.add_argument(
        "--output-root",
        default=str((Path(__file__).resolve().parent / "llm_optimizer_runs").resolve()),
        help="Root directory for JSONL logs and checkpoints.",
    )
    optimize_parser.add_argument(
        "--run-name",
        default=None,
        help="Run directory name under --output-root. Defaults to '<task>_population' in population mode or '<task>_react' in react mode.",
    )
    optimize_parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from checkpoint when available.",
    )
    optimize_parser.add_argument(
        "--simulation-timeout-seconds",
        type=int,
        default=DEFAULT_SIMULATION_TIMEOUT_SECONDS,
        help="Timeout for each RoboGrammar subprocess evaluation.",
    )
    optimize_parser.add_argument(
        "--evaluator-python",
        default=os.environ.get("ROBOGRAMMAR_PYTHON_EXECUTABLE", sys.executable),
        help="Python executable used by the evaluator subprocess.",
    )
    optimize_parser.add_argument(
        "--llm-base-url",
        default=(
            os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("ZAI_BASE_URL")
            or "http://127.0.0.1:8000/v1"
        ),
        help="OpenAI-compatible base URL for Designer and Predictor calls.",
    )
    optimize_parser.add_argument(
        "--api-key",
        default=(
            os.environ.get("OPENAI_API_KEY")
            or os.environ.get("ZAI_API_KEY")
            or os.environ.get("ZHIPUAI_API_KEY")
            or "lm-studio"
        ),
        help="API key for the LLM endpoint.",
    )
    optimize_parser.add_argument(
        "--designer-model",
        default=os.environ.get("DESIGNER_MODEL", "gemma4-31b"),
        help="Model name for the Designer LLM.",
    )
    optimize_parser.add_argument(
        "--predictor-model",
        default=os.environ.get("PREDICTOR_MODEL", "gemma4-31b"),
        help="Model name for the Predictor LLM when --predictor-mode=on.",
    )
    optimize_parser.add_argument(
        "--llm-timeout-seconds",
        type=int,
        default=int(os.environ.get("LLM_TIMEOUT_SECONDS", str(DEFAULT_LLM_TIMEOUT_SECONDS))),
        help="Timeout for each LLM API request.",
    )
    optimize_parser.add_argument(
        "--http-retries",
        type=int,
        default=DEFAULT_HTTP_RETRIES,
        help="Max transport retries for LLM calls.",
    )
    optimize_parser.add_argument(
        "--json-retries",
        type=int,
        default=DEFAULT_JSON_RETRIES,
        help="Max parse-repair retries for malformed LLM outputs.",
    )
    optimize_parser.add_argument(
        "--llm-min-request-interval-seconds",
        type=float,
        default=float(os.environ.get("LLM_MIN_REQUEST_INTERVAL_SECONDS", str(DEFAULT_LLM_MIN_REQUEST_INTERVAL_SECONDS))),
        help="Minimum spacing between two LLM API requests.",
    )
    optimize_parser.add_argument(
        "--llm-retry-base-delay-seconds",
        type=float,
        default=float(os.environ.get("LLM_RETRY_BASE_DELAY_SECONDS", str(DEFAULT_LLM_RETRY_BASE_DELAY_SECONDS))),
        help="Base backoff delay after retryable LLM failures such as HTTP 429.",
    )
    optimize_parser.add_argument(
        "--llm-retry-max-delay-seconds",
        type=float,
        default=float(os.environ.get("LLM_RETRY_MAX_DELAY_SECONDS", str(DEFAULT_LLM_RETRY_MAX_DELAY_SECONDS))),
        help="Maximum backoff delay after retryable LLM failures.",
    )
    optimize_parser.add_argument(
        "--llm-thinking-mode",
        choices=["disabled", "enabled"],
        default=os.environ.get("LLM_THINKING_MODE", DEFAULT_LLM_THINKING_MODE),
        help="Thinking mode passed to providers that support a 'thinking' option.",
    )
    optimize_parser.add_argument(
        "--designer-max-tokens",
        type=int,
        default=int(os.environ.get("DESIGNER_MAX_TOKENS", str(DEFAULT_DESIGNER_MAX_TOKENS))),
        help="Max tokens for the Designer LLM response.",
    )
    optimize_parser.add_argument(
        "--predictor-max-tokens",
        type=int,
        default=int(os.environ.get("PREDICTOR_MAX_TOKENS", str(DEFAULT_PREDICTOR_MAX_TOKENS))),
        help="Max tokens for the Predictor LLM response when --predictor-mode=on.",
    )
    optimize_parser.add_argument(
        "--designer-history-max-messages",
        type=int,
        default=int(os.environ.get("DESIGNER_HISTORY_MAX_MESSAGES", str(DEFAULT_DESIGNER_HISTORY_MAX_MESSAGES))),
        help="Maximum number of Designer conversation messages sent on each call.",
    )
    optimize_parser.add_argument(
        "--designer-temperature",
        type=float,
        default=float(os.environ.get("DESIGNER_TEMPERATURE", "0.3")),
        help="Sampling temperature for the Designer LLM.",
    )
    optimize_parser.add_argument(
        "--predictor-temperature",
        type=float,
        default=float(os.environ.get("PREDICTOR_TEMPERATURE", "0.01")),
        help="Sampling temperature for the Predictor LLM when --predictor-mode=on.",
    )
    optimize_noise_group = optimize_parser.add_mutually_exclusive_group()
    optimize_noise_group.add_argument(
        "--no-noise",
        dest="no_noise",
        action="store_true",
        help="Use no-noise task settings when supported by the RoboGrammar task.",
    )
    optimize_noise_group.add_argument(
        "--allow-noise",
        dest="no_noise",
        action="store_false",
        help="Allow the RoboGrammar task's default noise settings.",
    )
    optimize_parser.set_defaults(no_noise=True)

    evaluate_parser = subparsers.add_parser("evaluate", help="Internal subprocess evaluator.")
    evaluate_parser.add_argument("--rule-sequence-json", required=True, help="JSON array of rule indices.")
    evaluate_parser.add_argument("--task", default=DEFAULT_TASK, help="RoboGrammar task class name.")
    evaluate_parser.add_argument(
        "--grammar-file",
        default=DEFAULT_GRAMMAR_FILE,
        help="Path to the RoboGrammar .dot file.",
    )
    evaluate_parser.add_argument(
        "--mpc-procs",
        type=int,
        default=DEFAULT_MPC_PROCS,
        help="Number of MPC worker processes/threads.",
    )
    evaluate_parser.add_argument("--opt-seed", type=int, default=0, help="Deterministic optimization seed.")
    evaluate_parser.add_argument(
        "--score-mode",
        choices=["reward", "fitness"],
        default=DEFAULT_SCORE_MODE,
        help="Internal evaluator score mode.",
    )
    evaluate_parser.add_argument(
        "--repo-root",
        default=str(Path(__file__).resolve().parent),
        help="Repository root containing the RoboGrammar subdirectory.",
    )
    evaluate_noise_group = evaluate_parser.add_mutually_exclusive_group()
    evaluate_noise_group.add_argument(
        "--no-noise",
        dest="no_noise",
        action="store_true",
        help="Use no-noise task settings when supported by the RoboGrammar task.",
    )
    evaluate_noise_group.add_argument(
        "--allow-noise",
        dest="no_noise",
        action="store_false",
        help="Allow the RoboGrammar task's default noise settings.",
    )
    evaluate_parser.set_defaults(no_noise=True)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    argv = list(argv if argv is not None else sys.argv[1:])
    if not argv or argv[0].startswith("-"):
        argv = ["optimize"] + argv

    args = parser.parse_args(argv)
    if args.command == "evaluate":
        return run_evaluate_subcommand(args)
    if args.search_mode == "population":
        return run_population_optimizer(args)
    return run_optimizer(args)


if __name__ == "__main__":
    raise SystemExit(main())
