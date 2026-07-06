"""
runs LNS with RL (Q-Learning) on a given instance
python main_rl.py
"""
import os

from a_reader import Instance
from e_lns_rl import LNS_RL
from f_results import plot_results, print_solution, print_coverage, print_violations_detail

# project root (parent of src/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INSTANCES_DIR = os.path.join(PROJECT_ROOT, "Instances2000")


def main(txt_file,
         max_iterations=80,
         destroy_rate=0.15,
         time_limit_repair=8,
         no_plot=False):

    print(f"Loading instance: {txt_file}")
    instance = Instance(txt_file)
    instance.read_instance()

    n_slots = instance.nb_of_employees * instance.sched_len
    print(f"{instance.nb_of_employees} employees, {instance.sched_len} days, {instance.nb_of_shift} shifts ({n_slots} slots)")

    it = max_iterations
    rate = destroy_rate
    repair = time_limit_repair
    print(f"Params: {it} iters, destroy={rate}, repair={repair}s")

    print(f"Running LNS-RL...")
    lns = LNS_RL(instance)
    best_sol, best_cost, results = lns.run(
        max_iterations    = it,
        destroy_rate      = rate,
        time_limit_repair = repair,
    )

    print(f"\nFinal schedule (first 10 employees):")
    print_solution(best_sol, instance, max_employees=10)
    print_coverage(best_sol, instance)
    print_violations_detail(best_sol, instance)

    print(f"\nSaving plots...")
    if not no_plot:
        plot_results(results, save_path="lns_rl_results.png")
    else:
        # save without showing (batch mode)
        import matplotlib
        matplotlib.use("Agg")
        plot_results(results, save_path="lns_rl_results.png")

    if best_cost == 0:
        print("Feasible solution found!")
    else:
        print(f"Final cost: {best_cost}")
        init = results["cost_history"][0]
        if init > 0:
            improvement = init - best_cost
            improvement_pct = 100 * improvement / init
            print(f"Improvement from greedy: {improvement} ({improvement_pct:.1f}%)")

    print(f"Plots saved to lns_rl_results.png")

    return best_sol, best_cost, results


INSTANCE_FILE = os.path.join(INSTANCES_DIR, "Example1.txt") # change this
MAX_ITERATIONS = 80
DESTROY_RATE = 0.15
TIME_LIMIT_REPAIR = 8
NO_PLOT = False


if __name__ == "__main__":
    main(
        txt_file          = INSTANCE_FILE,
        max_iterations    = MAX_ITERATIONS,
        destroy_rate      = DESTROY_RATE,
        time_limit_repair = TIME_LIMIT_REPAIR,
        no_plot           = NO_PLOT,
    )
