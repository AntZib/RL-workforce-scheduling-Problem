

# LNS with Multi-Armed Bandit (e-Greedy)

from c_destroying import destroy_random_employees, destroy_time_window, destroy_worst_employees
import numpy as np
import time
from collections import deque
from b_greedy_sol import greedy_with_memory, evaluate_solution_v2
from d_repairing import repair_with_cp

class LNS_MAB:
    """LNS with MAB operator selection (e-Greedy)."""

    def __init__(self, instance):

        self.instance = instance

        # Destroy operators
        self.destroy_operators = [
            ("Random Employees", destroy_random_employees),
            ("Time Window", destroy_time_window),
            ("Worst Employees", destroy_worst_employees),
        ]

        self.nb_operators = len(self.destroy_operators)

        # MAB stats
        self.operator_rewards = [0.0] * self.nb_operators
        self.operator_counts = [0] * self.nb_operators

        # sliding window: keep last N rewards per operator
        self.window_size = 20
        self.reward_history = [deque(maxlen=self.window_size) for _ in range(self.nb_operators)]

        # e-greedy param
        self.epsilon = 0.3

    def select_operator(self):
        """
        select operator using e greedy 
    
        """
        # explore: random choice
        if np.random.random() < self.epsilon:
            return np.random.randint(self.nb_operators)

        # exploit: best average reward (in thesliding window)
        avg_rewards = []
        for i in range(self.nb_operators):
            if not self.reward_history[i]:
                avg_rewards.append(float('inf'))  # try untested operators first
            else:
                avg_rewards.append(np.mean(self.reward_history[i]))

        return np.argmax(avg_rewards)

    def update_operator_stats(self, operator_idx, reward):
        """updates MAB stats after using an operator."""
        self.operator_rewards[operator_idx] += reward
        self.operator_counts[operator_idx] += 1

        self.reward_history[operator_idx].append(reward)

    def calculate_reward(self, old_cost, new_cost, best_cost):
        """
        4 reward categories:
        new best = 3, better than current = 2, accepted worse = 1, rejected = 0
        """
        if new_cost < best_cost:
            return 3
        elif new_cost < old_cost:
            return 2
        # 1 and 0 are assigned after acceptance decision in the main loop
        return None  # will be set later

    def run(self, max_iterations=100, destroy_rate=0.15, time_limit_repair=10):
        """
        main loop.
        """
        print("LNS-MAB starting...")
        print("Generating initial solution (greedy)...")
        start_time = time.time()

        current_solution = greedy_with_memory(self.instance)
        current_cost = evaluate_solution_v2(current_solution, self.instance)

        best_solution = current_solution.copy()
        best_cost = current_cost

        init_time = time.time() - start_time
        print(f"Initial solution: cost = {current_cost} (generated in {init_time:.2f}s)")

        # History for analysis
        cost_history = [current_cost]
        best_cost_history = [best_cost]
        operator_usage = [0] * self.nb_operators
        iteration_times = []

        iterations_since_improvement = 0
        consecutive_failures = 0
        adaptive_time_limit = time_limit_repair

        print(f"Starting optimization ({max_iterations} iterations)...")

        # Main LNS loop
        for iteration in range(max_iterations):
            iter_start = time.time()

            print(f"\nIteration {iteration + 1}/{max_iterations}")

            # selecting operator via e-Greedy
            operator_idx = self.select_operator()
            operator_name, destroy_op = self.destroy_operators[operator_idx]
            operator_usage[operator_idx] += 1

            # display avg rewards
            avg = self.operator_rewards[operator_idx] / max(self.operator_counts[operator_idx], 1)
            print(f"Operator: {operator_name} (avg reward: {avg:.2f}, epsilon={self.epsilon:.2f})")

            # destroy
            fixed_vars = destroy_op(current_solution, self.instance, destroy_rate)

            nb_destroyed = len(current_solution) - len(fixed_vars)
            destroy_pct = 100 * nb_destroyed / len(current_solution)
            print(f"  Destroyed: {nb_destroyed}/{len(current_solution)} vars ({destroy_pct:.1f}%)")

            # repair
            if consecutive_failures >= 3:
                adaptive_time_limit = min(time_limit_repair * 1.5, time_limit_repair * 2)
                print(f"  increasing repair time to {adaptive_time_limit:.1f}s")

            print(f"  repairing (time limit: {adaptive_time_limit:.1f}s)...")
            repair_start = time.time()
            new_solution = repair_with_cp(
                self.instance,
                fixed_vars,
                adaptive_time_limit,
                hint_solution=current_solution
            )
            repair_time = time.time() - repair_start

            if new_solution is None:
                print(f"  repair failed ({repair_time:.2f}s)")
                self.update_operator_stats(operator_idx, 0)  # rejected
                iterations_since_improvement += 1
                consecutive_failures += 1
                cost_history.append(current_cost)
                best_cost_history.append(best_cost)
                iteration_times.append(time.time() - iter_start)
                continue

            print(f"  repair ok ({repair_time:.2f}s)")
            consecutive_failures = 0
            adaptive_time_limit = time_limit_repair

            # evaluate
            new_cost = evaluate_solution_v2(new_solution, self.instance)

            is_new_best = new_cost < best_cost
            reward = self.calculate_reward(current_cost, new_cost, best_cost)
            #print(f"  debug: old={current_cost} new={new_cost} best={best_cost} reward={reward}")

            print(f"  Cost: {new_cost} | Current: {current_cost} | Best: {best_cost}")

            # SA acceptance
            # tried T0=50 with geometric cooling but converged too slow
            #temperature = 50 * (0.95 ** iteration)
            temperature = max(1, 20 - 0.1 * iteration)

            accept = False

            if new_cost <= current_cost:
                accept = True
            elif temperature > 1:
                delta = new_cost - current_cost
                prob = np.exp(-delta / temperature)
                if np.random.random() < prob:
                    accept = True
                    print(f"  accepted by SA (T={temperature:.1f}, p={prob:.3f})")

            # assign final reward based on acceptance
            if reward is None:  # not best and not better
                reward = 1 if accept else 0

            self.update_operator_stats(operator_idx, reward)
            print(f"  Reward: {reward}")

            # update solution
            if accept:
                current_solution = new_solution
                current_cost = new_cost
                print("  accepted")

                if is_new_best:
                    best_solution = new_solution
                    best_cost = new_cost
                    iterations_since_improvement = 0
                    print(f"  new best! cost={best_cost}")
                else:
                    iterations_since_improvement += 1
            else:
                print("  rejected")
                iterations_since_improvement += 1

            cost_history.append(current_cost)
            best_cost_history.append(best_cost)
            iteration_times.append(time.time() - iter_start)

        total_time = time.time() - start_time

        # final stats
        print(f"\n--- Done ---")
        print(f"Best cost: {best_cost} (initial: {cost_history[0]})")
        print(f"Improvement: {cost_history[0] - best_cost} ({100*(cost_history[0]-best_cost)/max(cost_history[0],1):.1f}%)")
        print(f"Time: {total_time:.2f}s (avg {np.mean(iteration_times):.2f}s/iter)")

        print(f"\nOperator stats:")
        for i, (name, _) in enumerate(self.destroy_operators):
            used = operator_usage[i]
            avg_reward = self.operator_rewards[i] / max(self.operator_counts[i], 1)
            print(f"  {name}: used {used}x, avg reward {avg_reward:.2f}")

        return best_solution, best_cost, {
            'cost_history': cost_history,
            'best_cost_history': best_cost_history,
            'operator_usage': operator_usage,
            'operator_names': [name for name, _ in self.destroy_operators],
            'operator_rewards': self.operator_rewards,
            'operator_counts': self.operator_counts,
            'iteration_times': iteration_times
        }