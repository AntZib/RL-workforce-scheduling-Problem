# code for visualisation of the results

import matplotlib.pyplot as plt
from a_reader import Instance, SHIFT_MAP
from e_multibanding import LNS_MAB
from b_greedy_sol import evaluate_solution_v2_detailed

def plot_results(results, save_path=None):
    """
    analysis plots
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # fig 1: cost evolution
    ax = axes[0, 0]
    ax.plot(results['cost_history'], label='Current Cost', alpha=0.7)
    ax.plot(results['best_cost_history'], label='Best Cost', linewidth=2)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Cost (violations)')
    ax.set_title('Solution Quality Evolution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # fig 2: operator usage
    ax = axes[0, 1]
    ax.bar(range(len(results['operator_usage'])), results['operator_usage'])
    ax.set_xticks(range(len(results['operator_names'])))
    ax.set_xticklabels(results['operator_names'], rotation=45, ha='right')
    ax.set_ylabel('Times Used')
    ax.set_title('Destroy Operator Usage (MAB Selection)')
    ax.grid(True, alpha=0.3, axis='y')
    
    # fig 3: operator average rewards
    ax = axes[1, 0]
    op_rewards = results.get('operator_rewards', results.get('operator_scores', [0]*3))
    avg_rewards = [
        op_rewards[i] / max(results['operator_counts'][i], 1)
        for i in range(len(op_rewards))
    ]
    colors = ['green' if r > 0 else 'red' for r in avg_rewards]
    ax.bar(range(len(avg_rewards)), avg_rewards, color=colors, alpha=0.7)
    ax.set_xticks(range(len(results['operator_names'])))
    ax.set_xticklabels(results['operator_names'], rotation=45, ha='right')
    ax.set_ylabel('Average Reward')
    ax.set_title('Operator Performance (MAB Learning)')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.grid(True, alpha=0.3, axis='y')
    
    # fig 4: Iteration times
    ax = axes[1, 1]
    ax.plot(results['iteration_times'], alpha=0.7)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Time (seconds)')
    ax.set_title('Iteration Computation Time')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nPlots saved to: {save_path}")
    
    plt.show()


def print_solution(solution, instance, max_employees=10):
    """
    print the sched in the right format
    """
    print("\n" + "=" * 80)
    print("SCHEDULE")
    print("=" * 80)

    nb_to_show = min(max_employees, instance.nb_of_employees)

    for e in range(nb_to_show):
        row = f"Employee {e+1:2d}: "
        for d in range(instance.sched_len):
            t = e * instance.sched_len + d
            for s in range(instance.nb_of_shift + 1):
                if solution[(t, s)] == 1:
                    row += SHIFT_MAP[s]
                    break
        print(row)

    if instance.nb_of_employees > max_employees:
        print(f"... ({instance.nb_of_employees - max_employees} more employees)")

    print("=" * 80)


def print_coverage(solution, instance):
    """
    covergae stats compared to R matrix
    """
    print("\n" + "=" * 80)
    print("COVERAGE ANALYSIS")
    print("=" * 80)

    total_over = 0
    total_under = 0
    perfect_days = 0

    for day in range(min(instance.sched_len, 10)):  # show ten first day
        print(f"\nDay {day + 1}:")
        for shift in range(1, instance.nb_of_shift + 1):
            required = instance.R_matrix[shift - 1, day]
            actual = sum(
                solution[(emp * instance.sched_len + day, shift)]
                for emp in range(instance.nb_of_employees)
            )
            diff = actual - required
            status = "[OK]" if diff == 0 else (" [+]" if diff > 0 else " [-]")
            print(f"  Shift {shift}: {actual:2d}/{required:2d} {status}")

            if diff > 0:
                total_over += diff
            elif diff < 0:
                total_under += abs(diff)

    
    for day in range(instance.sched_len):
        day_perfect = True
        for shift in range(1, instance.nb_of_shift + 1):
            required = instance.R_matrix[shift - 1, day]
            actual = sum(
                solution[(emp * instance.sched_len + day, shift)]
                for emp in range(instance.nb_of_employees)
            )
            if actual != required:
                day_perfect = False
                diff = actual - required
                if diff > 0:
                    total_over += diff
                else:
                    total_under += abs(diff)
        if day_perfect:
            perfect_days += 1

    print("\n" + "-" * 80)
    print(f"TOTAL STATISTICS (all {instance.sched_len} days):")
    print(f"  Perfect days       : {perfect_days}/{instance.sched_len}")
    print(f"  Total overcoverage : {total_over}")
    print(f"  Total undercoverage: {total_under}")
    print(f"  Total violations   : {total_over + total_under}")
    print("=" * 80)


def print_violations_detail(solution, instance):
    """
     print details of violations
    """
    # use detail evaluation function 
    cost, violations = evaluate_solution_v2_detailed(solution, instance)


    print("\n" + "=" * 80)
    print("VIOLATIONS DETAIL ")
    print("=" * 80)
    print(f"  1 shift per slot       : {violations['one_shift_per_slot']} (w=1000)")

    print("Hard constraints:")
    print(f"  Forbidden sequences    : {violations['forbidden_sequences']} (w=200)")
    print(f"  Max consecutive blocks : {violations['max_blocks']} (w=150)")
    print(f"  Max work blocks        : {violations['max_work_blocks']} (w=150)")

    hard_total = (violations['one_shift_per_slot'] +
                  violations['forbidden_sequences'] +
                  violations['max_blocks'] +
                  violations['max_work_blocks'])
    print(f"  -> hard total: {hard_total}")

    print("Soft constraints:")
    print(f"  Min consecutive blocks : {violations['min_blocks']} (w=30)")
    print(f"  Min work blocks        : {violations['min_work_blocks']} (w=30)")
    print(f"  Coverage (R_matrix)    : {violations['coverage']} (w=10)")

    soft_total = (violations['coverage'] +
                  violations['min_blocks'] +
                  violations['min_work_blocks'])
    print(f"  -> soft total: {soft_total}")

    print(f"\nWeighted cost: {cost}")

    return violations


