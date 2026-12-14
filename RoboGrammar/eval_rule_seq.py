#!/usr/bin/env python3
"""Minimal, self-contained "rule sequence -> reward" evaluator for RoboGrammar.

Designed to run headless inside the Singularity image (PYTHONPATH=/app).
Only depends on pyrobotdesign + numpy + tasks.py -- the graph/sim helpers are
inlined from examples/design_search/design_search.py so we never import the
heavier mcts/env modules.

Usage (inside the container):
    python3 /app/eval_rule_seq.py --task FlatTerrainTask \
        --grammar-file /app/data/designs/grammar_apr30.dot \
        --rule-sequence "0, 7, 1, 13, 1, 2, 16, 12, 13, 6, 4, 19, 4, 17, 5, 3, 2, 16, 4, 5, 18, 9, 8, 9, 9, 8"

Prints a single JSON line: {"success", "reward", "rule_sequence", "task", ...}
"""
import argparse
import json
import os
import sys

import numpy as np

# Make pyrobotdesign + tasks importable inside the container (or on a host build).
APP = os.environ.get("ROBOGRAMMAR_APP", "/app")
for _p in (
    os.path.join(APP, "build/examples/python_bindings"),
    os.path.join(APP, "examples/design_search"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pyrobotdesign as rd  # noqa: E402
import tasks as task_module  # noqa: E402


# ---- inlined from examples/design_search/design_search.py (no mcts/env deps) ----
def make_initial_graph():
    n0 = rd.Node()
    n0.name = "robot"
    n0.attrs.label = "robot"
    g = rd.Graph()
    g.nodes = [n0]
    return g


def get_applicable_matches(rule, graph):
    for match in rd.find_matches(rule.lhs, graph):
        if rd.check_rule_applicability(rule, graph, match):
            yield match


def has_nonterminals(graph):
    for node in graph.nodes:
        if node.attrs.shape == rd.LinkShape.NONE:
            return True
    for edge in graph.edges:
        if edge.attrs.joint_type == rd.JointType.NONE:
            return True
    return False


def make_graph(rules, rule_sequence):
    graph = make_initial_graph()
    for r in rule_sequence:
        matches = list(get_applicable_matches(rules[r], graph))
        if matches:
            graph = rd.apply_rule(rules[r], graph, matches[0])
        else:
            raise ValueError(f"rule {r} has no applicable matches at this point")
    return graph


def build_normalized_robot(graph):
    robot = rd.build_robot(graph)
    body_links = []
    total_body_length = 0.0
    target_mass = 0.0
    for link in robot.links:
        if np.isclose(link.radius, 0.045):
            body_links.append(link)
            total_body_length += link.length
            target_mass = link.length * link.density
    if body_links:
        body_density = target_mass / total_body_length
        for link in body_links:
            link.density = body_density
    return robot


def presimulate(robot):
    temp_sim = rd.BulletSimulation()
    temp_sim.add_robot(robot, np.zeros(3), rd.Quaterniond(0.0, 0.0, 1.0, 0.0))
    temp_sim.step()
    robot_idx = temp_sim.find_robot_index(robot)
    lower = np.zeros(3)
    upper = np.zeros(3)
    temp_sim.get_robot_world_aabb(robot_idx, lower, upper)
    return [-upper[0], -lower[1], 0.0], temp_sim.robot_has_collision(robot_idx)


def simulate(robot, task, opt_seed, thread_count):
    """Single-episode MPC rollout; returns (input_sequence, mean_reward)."""
    robot_init_pos, has_self_collision = presimulate(robot)
    if has_self_collision:
        return None, None

    def make_sim_fn():
        sim = rd.BulletSimulation(task.time_step)
        task.add_terrain(sim)
        sim.add_robot(robot, robot_init_pos, rd.Quaterniond(0.0, 0.0, 1.0, 0.0))
        return sim

    main_sim = make_sim_fn()
    robot_idx = main_sim.find_robot_index(robot)
    dof_count = main_sim.get_robot_dof_count(robot_idx)
    value_estimator = rd.NullValueEstimator()
    input_sampler = rd.DefaultInputSampler()
    objective_fn = task.get_objective_fn()

    optimizer = rd.MPPIOptimizer(
        1.0, task.discount_factor, dof_count, task.interval, task.horizon, 512,
        thread_count, opt_seed, make_sim_fn, objective_fn, value_estimator,
        input_sampler,
    )
    optimizer.update()
    optimizer.set_sample_count(64)
    main_sim.save_state()

    input_sequence = np.zeros((dof_count, task.episode_len))
    rewards = np.zeros(task.episode_len * task.interval)
    for j in range(task.episode_len):
        optimizer.update()
        input_sequence[:, j] = optimizer.input_sequence[:, 0]
        optimizer.advance(1)
        for k in range(task.interval):
            main_sim.set_joint_targets(robot_idx, input_sequence[:, j].reshape(-1, 1))
            task.add_noise(main_sim, j * task.interval + k)
            main_sim.step()
            rewards[j * task.interval + k] = objective_fn(main_sim)
    main_sim.restore_state()
    return input_sequence, float(np.mean(rewards))


def parse_rule_sequence(raw):
    raw = raw.strip()
    if raw.startswith("["):
        return [int(x) for x in json.loads(raw)]
    return [int(x) for x in raw.replace(",", " ").split()]


def main():
    ap = argparse.ArgumentParser(description="RoboGrammar rule sequence -> reward")
    ap.add_argument("--task", default="FlatTerrainTask", help="Task class in tasks.py")
    ap.add_argument(
        "--grammar-file",
        default=os.path.join(APP, "data/designs/grammar_apr30.dot"),
        help="Grammar .dot file",
    )
    ap.add_argument("--rule-sequence", required=True,
                    help='JSON list "[0,7,1]" or "0, 7, 1" separated ints')
    ap.add_argument("--seed", type=int, default=0, help="MPC optimizer seed")
    ap.add_argument("--jobs", type=int, default=4, help="MPC worker threads")
    args = ap.parse_args()

    rule_seq = parse_rule_sequence(args.rule_sequence)
    try:
        task = getattr(task_module, args.task)()
        graphs = rd.load_graphs(args.grammar_file)
        rules = [rd.create_rule_from_graph(g) for g in graphs]
        for r in rule_seq:
            if r < 0 or r >= len(rules):
                raise ValueError(f"rule index {r} out of range (0..{len(rules) - 1})")
        graph = make_graph(rules, rule_seq)
        if has_nonterminals(graph):
            print(json.dumps({
                "success": False, "reward": None,
                "error": "incomplete design: nonterminals remain",
                "rule_sequence": rule_seq, "task": args.task,
            }))
            return 0
        robot = build_normalized_robot(graph)
        _, reward = simulate(robot, task, args.seed, args.jobs)
        valid = reward is not None and reward <= task.result_bound
        print(json.dumps({
            "success": bool(valid), "reward": reward,
            "num_rules": len(rules), "rule_sequence": rule_seq,
            "task": args.task, "result_bound": task.result_bound,
        }))
        return 0
    except Exception as exc:  # noqa: BLE001 - report any failure as JSON
        print(json.dumps({
            "success": False, "reward": None,
            "error": f"{type(exc).__name__}: {exc}",
            "rule_sequence": rule_seq, "task": args.task,
        }))
        return 1


if __name__ == "__main__":
    sys.exit(main())
