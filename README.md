# Rotating Workforce Scheduling - LNS

Project for TU Wien Optimization course. Implements Large Neighborhood Search for the rotating workforce scheduling problem, with two operator selection strategies (MAB and Q-Learning).

## How to run

Run `main.py` for the MAB version, `main_rl.py` for the RL version. Change the instance file path and parameters directly in the script.
`run_benchmark.py` runs all methods on multiple instances and exports results to CSV + plots.

Needs numpy, ortools, matplotlib and pandas (`pip install numpy ortools matplotlib pandas`).

## Structure

- `a_reader.py` : parses instance files
- `b_greedy_sol.py` : greedy initial solution + constraint evaluation
- `c_destroying.py` : destroy operators (random employees, time window, worst employees)
- `d_repairing.py` : CP-SAT repair with OR-Tools
- `e_multibanding.py` : LNS loop with epsilon-greedy MAB
- `e_lns_rl.py` : LNS loop with Q-Learning
- `f_results.py` : plotting utilities
