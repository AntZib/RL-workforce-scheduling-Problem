"""
benchmark MAB vs RL vs Random baseline
runs on multiple instances, produces plots + csv
python run_benchmark.py
"""

import os
import glob
import time
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from a_reader import Instance
from e_multibanding import LNS_MAB
from e_lns_rl import LNS_RL
from b_greedy_sol import evaluate_solution_v2_detailed

# project root (parent of src/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INSTANCES_DIR = os.path.join(PROJECT_ROOT, "Instances2000")




def run_single(instance_file, method, iterations, destroy_rate, repair_time):
    """
    Run a single method on a single instance.

    method: 'MAB', 'RL', or 'Random'
    Returns: (best_cost, results_dict, violations_dict, elapsed_time)
    """
    instance = Instance(instance_file)
    instance.read_instance()

    if method == "MAB":
        solver = LNS_MAB(instance)
    elif method == "RL":
        solver = LNS_RL(instance)
    elif method == "Random":
        solver = LNS_MAB(instance)
        solver.epsilon = 1.0  # always random selection

    start = time.time()
    best_sol, best_cost, results = solver.run(
        max_iterations=iterations,
        destroy_rate=destroy_rate,
        time_limit_repair=repair_time
    )
    elapsed = time.time() - start

    # detailed violations
    _, violations = evaluate_solution_v2_detailed(best_sol, instance)

    hard_violations = (violations['forbidden_sequences'] +
                       violations['max_blocks'] +
                       violations['max_work_blocks'])

    soft_violations = (violations['coverage'] +
                       violations['min_blocks'] +
                       violations['min_work_blocks'])

    return best_cost, results, violations, hard_violations, soft_violations, elapsed


# main benchmark


def run_benchmark(instances_dir, count=100, iterations=80, destroy_rate=0.20, repair_time=10, selected_methods=None):
    """
    Run benchmark on multiple instances.
    selected_methods: list of methods to run (e.g. ["MAB", "RL"]).
                      If None, runs all methods.
    """
    print("=" * 80)
    print("  BENCHMARK: " + " vs ".join(selected_methods) if selected_methods else "  BENCHMARK: Random vs MAB vs RL")
    print("=" * 80)

    # find instances
    pattern = os.path.join(instances_dir, "*.txt")
    all_files = glob.glob(pattern)

    if not all_files:
        print(f"[ERROR] No instances found in {instances_dir}")
        return

    random.shuffle(all_files)
    test_files = all_files[:count]
    #print(test_files)

    print(f"\nInstances: {len(all_files)} available, {count} selected")
    print(f"Iterations per run: {iterations}")
    print(f"Destroy rate: {destroy_rate}")
    print(f"Repair time limit: {repair_time}s")
    print(f"Methods: Random, MAB (e-Greedy), RL (Q-Learning)")

    instance_names = [os.path.basename(f) for f in test_files]
    print("\nSelected instances:")
    for i, name in enumerate(instance_names, 1):
        print(f"  {i}. {name}")

    # storage
    if selected_methods:
        methods = selected_methods
    else:
        methods = ["Random", "MAB", "RL"]
    all_results = {m: [] for m in methods}
    all_costs = {m: [] for m in methods}
    all_improvements = {m: [] for m in methods}
    all_hard_viols = {m: [] for m in methods}
    all_soft_viols = {m: [] for m in methods}
    all_times = {m: [] for m in methods}
    all_cost_histories = {m: [] for m in methods}
    all_operator_usage = {m: [] for m in methods}

    # run all
    for idx, instance_file in enumerate(test_files):
        basename = os.path.basename(instance_file)
        print(f"\n{'#' * 80}")
        print(f"INSTANCE {idx+1}/{count}: {basename}")
        print(f"{'#' * 80}")

        for method in methods:
            print(f"\n--- {method} ---")
            best_cost, results, violations, hard_viols, soft_viols, elapsed = run_single(
                instance_file, method, iterations, destroy_rate, repair_time
            )

            initial_cost = results['cost_history'][0]
            improvement_pct = 100 * (initial_cost - best_cost) / max(initial_cost, 1)

            all_costs[method].append(best_cost)
            all_improvements[method].append(improvement_pct)
            all_hard_viols[method].append(hard_viols)
            all_soft_viols[method].append(soft_viols)
            all_times[method].append(elapsed)
            all_cost_histories[method].append(results['best_cost_history'])
            all_operator_usage[method].append(results['operator_usage'])

            print(f"  Cost: {best_cost} | Improvement: {improvement_pct:.1f}% | "
                  f"Hard: {hard_viols} | Soft: {soft_viols} | Time: {elapsed:.1f}s")

    # summary table
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"\n{'Method':<10} {'Avg Cost':<12} {'Avg Improv%':<14} {'Avg Hard':<12} {'Avg Soft':<12} {'Avg Time(s)':<12}")
    print("-" * 72)

    for method in methods:
        avg_cost = np.mean(all_costs[method])
        avg_imp = np.mean(all_improvements[method])
        avg_hard = np.mean(all_hard_viols[method])
        avg_soft = np.mean(all_soft_viols[method])
        avg_time = np.mean(all_times[method])
        print(f"{method:<10} {avg_cost:<12.1f} {avg_imp:<14.1f} {avg_hard:<12.1f} {avg_soft:<12.1f} {avg_time:<12.1f}")

    # proportion of instances with non-zero improvement
    ref_method = methods[0]  # use first method as reference
    improved_mask = [all_improvements[ref_method][i] > 0.1 for i in range(count)]
    n_improved = sum(improved_mask)
    print(f"\nInstances with improvement: {n_improved}/{count} ({100*n_improved/count:.0f}%)")
    print(f"Instances with no improvement: {count - n_improved}/{count}")

    # plots
    method_colors = {"Random": "gray", "MAB": "blue", "RL": "green"}
    colors = [method_colors.get(m, "black") for m in methods]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # avg convergence curves (improved instances only)
    ax = axes[0, 0]
    if n_improved > 0:
        for method, color in zip(methods, colors):
            histories = [all_cost_histories[method][i] for i in range(count) if improved_mask[i]]
            max_len = max(len(h) for h in histories)
            padded = []
            for h in histories:
                padded.append(h + [h[-1]] * (max_len - len(h)))
            avg_curve = np.mean(padded, axis=0)
            ax.plot(avg_curve, label=method, color=color, linewidth=2)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Best Cost (avg)')
    ax.set_title(f'Average Convergence ({n_improved} Improved Instances)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # operator frequency
    ax = axes[0, 1]
    op_names = ["Random Emp.", "Time Window", "Worst Emp."]
    x = np.arange(len(op_names))
    width = 0.8 / len(methods)
    for i, (method, color) in enumerate(zip(methods, colors)):
        avg_usage = np.mean(all_operator_usage[method], axis=0)
        total = sum(avg_usage)
        freq = [u / max(total, 1) * 100 for u in avg_usage]
        ax.bar(x + i * width, freq, width, label=method, color=color, alpha=0.8)
    ax.set_xticks(x + width * len(methods) / 2)
    ax.set_xticklabels(op_names)
    ax.set_ylabel('Frequency (%)')
    ax.set_title('Operator Selection Frequency')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # improvement distribution
    ax = axes[1, 0]
    for i, (method, color) in enumerate(zip(methods, colors)):
        ax.hist(all_improvements[method], bins=20, alpha=0.5, label=method, color=color)
    ax.set_xlabel('Improvement (%)')
    ax.set_ylabel('Count')
    ax.set_title('Improvement Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # proportion improved
    ax = axes[1, 1]
    ax.bar(['Improved', 'No improvement'], [n_improved, count - n_improved],
           color=['green', 'red'], alpha=0.7)
    ax.set_ylabel('Number of instances')
    ax.set_title(f'Instance Improvement Rate ({n_improved}/{count})')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('benchmark_results.png', dpi=300, bbox_inches='tight')
    print(f"\nPlots saved: benchmark_results.png")

    # csv export
    csv_path = "benchmark_results.csv"
    with open(csv_path, 'w') as f:
        f.write("instance,method,cost,improvement_pct,hard_violations,soft_violations,time_s\n")
        for idx, instance_file in enumerate(test_files):
            basename = os.path.basename(instance_file)
            for method in methods:
                f.write(f"{basename},{method},{all_costs[method][idx]},"
                        f"{all_improvements[method][idx]:.1f},"
                        f"{all_hard_viols[method][idx]},"
                        f"{all_soft_viols[method][idx]},"
                        f"{all_times[method][idx]:.1f}\n")
    print(f"CSV saved: {csv_path}")

    print("\n" + "=" * 80)
    print("BENCHMARK COMPLETE")
    print("=" * 80)
    print("\nSelected instances:")
    for i, name in enumerate(instance_names, 1):
        print(f"  {i}. {name}")




COUNT = 100             # nb of instances to test
ITERATIONS = 50         # LNS iterations per run
DESTROY_RATE = 0.20
REPAIR_TIME = 10        # CP time limit in seconds
METHODS = None          # list like ["MAB", "RL"] or None for all

if __name__ == "__main__":
    run_benchmark(
        instances_dir=INSTANCES_DIR,
        count=COUNT,
        iterations=ITERATIONS,
        destroy_rate=DESTROY_RATE,
        repair_time=REPAIR_TIME,
        selected_methods=METHODS,
    )
