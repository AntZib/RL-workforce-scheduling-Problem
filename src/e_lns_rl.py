
# LNS with Q-Learning operator selection

from c_destroying import destroy_random_employees, destroy_time_window, destroy_worst_employees
import numpy as np
import time
from b_greedy_sol import greedy_with_memory, evaluate_solution_v2


class LNS_RL:
    """LNS with Q-Learning operator selection."""

    def __init__(self, instance):
        self.instance = instance

        # same destroy operators as MAB
        self.destroy_operators = [
            ("Random Employees", destroy_random_employees),
            ("Time Window", destroy_time_window),
            ("Worst Employees", destroy_worst_employees),
        ]

        self.nb_operators = len(self.destroy_operators)

        # Q-Learning parameters
        self.alpha = 0.1       # learning rate
        self.gamma = 0.95     # Discount factor
        self.epsilon = 0.3    # exploration rate (initial)
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995

        # Q-table : dict {state_key: [Q(s,a1), Q(s,a2), Q(s,a3)]}
        self.q_table = {}

        # Statistics
        self.state_visits = {}
        self.total_iterations = 0
        self.initial_cost = None  # set after greedy init

    def extract_state(self, solution, cost, iteration, max_iterations, best_cost):
        """discretize current state into (cost_level, progress) for Q-table.
        cost_level is relative to initial cost to avoid always being in level 3."""
        if self.initial_cost is None or self.initial_cost == 0:
            cost_level = 3
        else:
            ratio = cost / self.initial_cost
            if ratio < 0.25:
                cost_level = 0  # reduced by 75%+
            elif ratio < 0.50:
                cost_level = 1  # reduced by 50-75%
            elif ratio < 0.75:
                cost_level = 2  # reduced by 25-50%
            else:
                cost_level = 3  # reduced by less than 25%

        progress = min(2, int(3 * iteration / max(max_iterations, 1)))
        return (cost_level, progress)

    def select_operator_q_learning(self, state_key):
        """epsilon-greedy action selection from Q-table"""
        # init Q-values if new state
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.nb_operators)
        if state_key not in self.state_visits:
            self.state_visits[state_key] = 0

        self.state_visits[state_key] += 1

        if np.random.random() < self.epsilon:
            return np.random.randint(self.nb_operators)
        else:
            q_values = self.q_table[state_key]
            # if tie, pick randomly among best
            max_q = np.max(q_values)
            best_actions = np.where(q_values == max_q)[0]
            return np.random.choice(best_actions)

    def update_q_value(self, state_key, action, reward, next_state_key):
        """Q-Learning update rule"""
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.nb_operators)
        if next_state_key not in self.q_table:
            self.q_table[next_state_key] = np.zeros(self.nb_operators)

        # Q-Learning update
        current_q = self.q_table[state_key][action]
        max_next_q = np.max(self.q_table[next_state_key])

        new_q = current_q + self.alpha * (reward + self.gamma * max_next_q - current_q)
        self.q_table[state_key][action] = new_q

    def calculate_reward(self, old_cost, new_cost, best_cost):
        """4 reward categories: new best=3, better=2, accepted worse=1, rejected=0"""
        if new_cost < best_cost:
            return 3
        elif new_cost < old_cost:
            return 2
        return None  # set after acceptance decision

    def run(self, max_iterations=100, destroy_rate=0.15, time_limit_repair=10):
        """main LNS-RL loop"""
        print("LNS-RL starting...")
        print("Generating initial solution (greedy)...")
        start_time = time.time()

        current_solution = greedy_with_memory(self.instance)
        current_cost = evaluate_solution_v2(current_solution, self.instance)
        self.initial_cost = current_cost  # used for adaptive cost_level thresholds

        best_solution = current_solution.copy()
        best_cost = current_cost

        init_time = time.time() - start_time
        print(f"Initial solution: cost = {current_cost} (generated in {init_time:.2f}s)")

        # Import repair here to avoid circular imports
        from d_repairing import repair_with_cp

        # History for analysis
        cost_history = [current_cost]
        best_cost_history = [best_cost]
        operator_usage = [0] * self.nb_operators
        iteration_times = []
        epsilon_history = [self.epsilon]
        q_value_stats = []

        consecutive_failures = 0
        adaptive_time_limit = time_limit_repair

        print(f"Starting optimization ({max_iterations} iterations, alpha={self.alpha}, gamma={self.gamma})")

        # Main LNS loop
        for iteration in range(max_iterations):
            iter_start = time.time()
            self.total_iterations += 1

            print(f"\nIteration {iteration + 1}/{max_iterations}")

            # Extract current state
            state_key = self.extract_state(
                current_solution, current_cost, iteration, max_iterations, best_cost
            )

            # Select operator via Q-Learning
            operator_idx = self.select_operator_q_learning(state_key)
            operator_name, destroy_op = self.destroy_operators[operator_idx]
            operator_usage[operator_idx] += 1

            if state_key in self.q_table:
                q_vals = self.q_table[state_key]
                print(f"state={state_key}, Q={[f'{q:.1f}' for q in q_vals]}, op={operator_name}")
            else:
                print(f"op={operator_name} (new state)")

            # Destroy
            fixed_vars = destroy_op(current_solution, self.instance, destroy_rate)

            nb_destroyed = len(current_solution) - len(fixed_vars)
            destroy_pct = 100 * nb_destroyed / len(current_solution)
            print(f"  Destroyed: {nb_destroyed}/{len(current_solution)} vars ({destroy_pct:.1f}%)")

            # Repair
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
                reward = 0

                # same state after failure
                next_state_key = state_key
                self.update_q_value(state_key, operator_idx, reward, next_state_key)

                consecutive_failures += 1
                cost_history.append(current_cost)
                best_cost_history.append(best_cost)
                iteration_times.append(time.time() - iter_start)
                epsilon_history.append(self.epsilon)
                continue

            print(f"  repair ok ({repair_time:.2f}s)")
            consecutive_failures = 0
            adaptive_time_limit = time_limit_repair

            # Evaluate
            new_cost = evaluate_solution_v2(new_solution, self.instance)

            # Calculate reward (partial)
            is_new_best = new_cost < best_cost
            reward = self.calculate_reward(current_cost, new_cost, best_cost)

            print(f"  Cost: {new_cost} | Current: {current_cost} | Best: {best_cost}")

            # SA acceptance (same as MAB version)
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

            # Assign final reward based on acceptance
            if reward is None:
                reward = 1 if accept else 0

            print(f"  Reward: {reward}")

            if accept:
                current_solution = new_solution
                current_cost = new_cost
                print("  accepted")

                if is_new_best:
                    best_solution = new_solution
                    best_cost = new_cost
                    print(f"  new best! cost={best_cost}")
            else:
                print("  rejected")

            # next_state reflects the actual state after acceptance decision
            next_state_key = self.extract_state(
                current_solution, current_cost, iteration + 1, max_iterations, best_cost
            )
            self.update_q_value(state_key, operator_idx, reward, next_state_key)

            cost_history.append(current_cost)
            best_cost_history.append(best_cost)
            iteration_times.append(time.time() - iter_start)

            # Decay epsilon
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
            epsilon_history.append(self.epsilon)

            # Track Q-value statistics
            if state_key in self.q_table:
                q_vals = self.q_table[state_key]
                q_value_stats.append({
                    'iteration': iteration,
                    'mean_q': np.mean(q_vals),
                    'max_q': np.max(q_vals),
                    'std_q': np.std(q_vals)
                })

        total_time = time.time() - start_time

        improvement = cost_history[0] - best_cost
        improvement_pct = 100 * improvement / max(cost_history[0], 1)
        print(f"\n--- Done ---")
        print(f"Best cost: {best_cost} (initial: {cost_history[0]})")
        print(f"Improvement: {improvement} ({improvement_pct:.1f}%)")
        print(f"Time: {total_time:.2f}s (avg {np.mean(iteration_times):.2f}s/iter)")

        print(f"\nOperator stats:")
        for i, (name, _) in enumerate(self.destroy_operators):
            used = operator_usage[i]
            # avg Q-value across all states
            q_vals_for_op = [state_q[i] for state_q in self.q_table.values()]
            avg_q = np.mean(q_vals_for_op) if q_vals_for_op else 0
            print(f"  {name}: used {used}x, avg Q={avg_q:+.2f}")

        print(f"Q-table: {len(self.q_table)} states, final eps={self.epsilon:.3f}")

        return best_solution, best_cost, {
            'cost_history': cost_history,
            'best_cost_history': best_cost_history,
            'operator_usage': operator_usage,
            'operator_names': [name for name, _ in self.destroy_operators],
            'iteration_times': iteration_times,
            'epsilon_history': epsilon_history,
            'q_value_stats': q_value_stats,
            'q_table': self.q_table,
            'state_visits': self.state_visits
        }

