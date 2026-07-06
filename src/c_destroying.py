import numpy as np
#import random


def destroy_random_employees(solution, instance, destroy_rate=0.1):
    nb_to_destroy = max(1, int(instance.nb_of_employees * destroy_rate))
    employees = np.random.choice(instance.nb_of_employees, nb_to_destroy, replace=False)

    fixed = {}
    for (t, s), v in solution.items():
        emp = t // instance.sched_len
        if emp not in employees:
            fixed[(t, s)] = v
    return fixed


def destroy_time_window(solution, instance, destroy_rate=0.1):
    window = max(1, int(instance.sched_len * destroy_rate))
    start = np.random.randint(0, instance.sched_len - window + 1)

    fixed = {}
    for (t, s), v in solution.items():
        day = t % instance.sched_len
        if day < start or day >= start + window:
            fixed[(t, s)] = v
    return fixed


def destroy_worst_employees(solution, instance, destroy_rate=0.1):
    """
    destroys employees who contribute most to constraint violations:
    - coverage deviation vs R_matrix
    - max consecutive block violations (per employee)
    - forbidden sequence violations (per employee)
    """
    employee_scores = np.zeros(instance.nb_of_employees)

    for emp in range(instance.nb_of_employees):
        base = emp * instance.sched_len

        # get this employee's shift sequence
        emp_shifts = []
        for day in range(instance.sched_len):
            t = base + day
            emp_shift = 0
            for s in range(instance.nb_of_shift + 1):
                if solution.get((t, s), 0) == 1:
                    emp_shift = s
                    break
            emp_shifts.append(emp_shift)

        # coverage score
        for day in range(instance.sched_len):
            emp_shift = emp_shifts[day]
            if emp_shift == 0:
                continue
            actual = sum(
                solution.get((e * instance.sched_len + day, emp_shift), 0)
                for e in range(instance.nb_of_employees)
            )
            required = instance.R_matrix[emp_shift - 1, day]
            if actual > required:
                employee_scores[emp] += 1.0
            elif actual < required:
                employee_scores[emp] += 0.5

        # max consecutive block violations (cyclic within this employee's schedule)
        L = instance.sched_len
        for s in range(instance.nb_of_shift + 1):
            max_b = instance.all_max_block[s]
            for start in range(L):
                count = sum(1 for k in range(max_b + 1) if emp_shifts[(start + k) % L] == s)
                if count > max_b:
                    employee_scores[emp] += 2.0

        # forbidden sequence violations (cyclic within this employee's schedule)
        for forbidden in instance.restricted_shifts:
            seq_len = len(forbidden)
            for start in range(L):
                if all(emp_shifts[(start + k) % L] == forbidden[k] for k in range(seq_len)):
                    employee_scores[emp] += 3.0

    # small noise to avoid always picking the same employees
    employee_scores += np.random.rand(instance.nb_of_employees) * 0.5

    sorted_emp = np.argsort(employee_scores)[::-1]
    nb = max(1, int(instance.nb_of_employees * destroy_rate))
    to_destroy = sorted_emp[:nb]

    fixed = {}
    for (t, s), v in solution.items():
        emp = t // instance.sched_len
        if emp not in to_destroy:
            fixed[(t, s)] = v
    return fixed
