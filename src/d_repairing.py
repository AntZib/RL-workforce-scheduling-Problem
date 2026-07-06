
# repairs destruction using CP
# inspired by https://zayenz.se/blog/post/rotating-workforce-scheduling/
# and https://developers.google.com/optimization/scheduling/employee_scheduling
from ortools.sat.python import cp_model


def repair_with_cp(instance, fixed_vars, time_limit=5, hint_solution=None):
    """fills destroyed slots using CP-SAT, returns new solution or None"""
    model     = cp_model.CpModel()
    sched_len = instance.sched_len
    nb_emp    = instance.nb_of_employees
    nb_shift  = instance.nb_of_shift
    dim       = sched_len * nb_emp
    total_slots = dim


    # variables
  
    schedule = {}
    for t in range(dim):
        for s in range(nb_shift + 1):
            schedule[(t, s)] = model.NewBoolVar(f"x_{t}_{s}")


    # fix non destroyed variables
    for (t, s), v in fixed_vars.items():
        model.Add(schedule[(t, s)] == int(v))

    
    # warm start
    if hint_solution is not None:
        for t in range(dim):
            for s in range(nb_shift + 1):
                model.AddHint(schedule[(t, s)],
                              int(hint_solution.get((t, s), 0)))

   
    # hard constraints


    # 1 shift per slot 
    for t in range(dim):
        model.AddExactlyOne(schedule[(t, s)] for s in range(nb_shift + 1))

    # Max consecutives bloc per shift
    # for each shift : check that no window of size maxblock +1 contains only this shift 
    
    for s in range(nb_shift + 1):
        max_b = instance.all_max_block[s]

        # each starting position : count the nb of slot of shift s in the window
        for start_idx in range(total_slots):
            window = []
            for k in range(max_b + 1):
                global_idx = (start_idx + k) % total_slots
                window.append(schedule[(global_idx, s)])
            model.Add(sum(window) <= max_b)


    # Max of working days 
    max_w = instance.max_len_work_block

    for start_idx in range(total_slots):
        
        # each starting position : count the nb of working day in the window
        work_vars = []
        for k in range(max_w + 1):
            global_idx = (start_idx + k) % total_slots
            # working day = slot >0
            work_day = sum(schedule[(global_idx, s)] for s in range(1, nb_shift + 1))
            work_vars.append(work_day)
        model.Add(sum(work_vars) <= max_w)

    # forbidden sequences
    for forbidden in instance.restricted_shifts:
        L = len(forbidden)

        for start_idx in range(total_slots):
            # the sequence [start_idx, start_idx+L) can not be `forbidden`
            model.AddBoolOr([
                schedule[((start_idx + k) % total_slots, forbidden[k])].Not()
                for k in range(L)
            ])

  
    # soft constraints -> penalties ( for minimizing)

    penalties = []

    # R_matrix coverage penalty
    W_COVERAGE = 10
    for s in range(1, nb_shift + 1):
        for day in range(sched_len):
            shift_sum = sum(schedule[(emp * sched_len + day, s)]
                           for emp in range(nb_emp))
            req   = int(instance.R_matrix[s - 1, day])
            over  = model.NewIntVar(0, nb_emp, f"ov_{s}_{day}")
            under = model.NewIntVar(0, nb_emp, f"un_{s}_{day}")
            model.Add(shift_sum - req == over - under)
            penalties.append(W_COVERAGE * over)
            penalties.append(W_COVERAGE * under)

    # min consecutive shift penalty
    W_MIN_BLOCK = 30
    for s in range(nb_shift + 1):
        min_b = instance.all_min_block[s]
        if min_b <= 1:
            continue

        for start_idx in range(total_slots):
            t      = start_idx
            t_prev = (start_idx - 1) % total_slots

            # start_seq = 1 if we start `s` shift block 
            start_seq = model.NewBoolVar(f"ss_{s}_{start_idx}")
            model.AddBoolAnd([
                schedule[(t, s)],
                schedule[(t_prev, s)].Not()
            ]).OnlyEnforceIf(start_seq)
            
            model.AddBoolOr([
                schedule[(t, s)].Not(),
                schedule[(t_prev, s)]
            ]).OnlyEnforceIf(start_seq.Not())

            # if block is too short : add penalty for each missing slot
            for k in range(1, min_b):
                t_next  = (start_idx + k) % total_slots
                missing = model.NewBoolVar(f"ms_{s}_{start_idx}_{k}")
                # missing=1 if start_seq=1 AND k position is not `s`
                model.Add(schedule[(t_next, s)] == 0).OnlyEnforceIf(
                    [start_seq, missing])
                model.Add(schedule[(t_next, s)] == 1).OnlyEnforceIf(
                    [start_seq, missing.Not()])
                model.Add(missing == 0).OnlyEnforceIf(start_seq.Not())
                penalties.append(W_MIN_BLOCK * missing)

    # min working days in a row
    W_MIN_WORK = 30
    min_w = instance.min_len_work_block
    if min_w > 1:
        for start_idx in range(total_slots):
            t      = start_idx
            t_prev = (start_idx - 1) % total_slots

            is_work = model.NewBoolVar(f"iw_{start_idx}")
            model.Add(
                sum(schedule[(t, s)] for s in range(1, nb_shift + 1)) >= 1
            ).OnlyEnforceIf(is_work)
            model.Add(
                sum(schedule[(t, s)] for s in range(1, nb_shift + 1)) == 0
            ).OnlyEnforceIf(is_work.Not())

            was_off = model.NewBoolVar(f"wo_{start_idx}")
            model.Add(schedule[(t_prev, 0)] == 1).OnlyEnforceIf(was_off)
            model.Add(schedule[(t_prev, 0)] == 0).OnlyEnforceIf(was_off.Not())

            start_work = model.NewBoolVar(f"sw_{start_idx}")
            model.AddBoolAnd([is_work, was_off]).OnlyEnforceIf(start_work)
            model.AddBoolOr([is_work.Not(),
                              was_off.Not()]).OnlyEnforceIf(start_work.Not())

            for k in range(1, min_w):
                t_next  = (start_idx + k) % total_slots
                missing = model.NewBoolVar(f"mw_{start_idx}_{k}")
                model.Add(
                    sum(schedule[(t_next, s)] for s in range(1, nb_shift + 1)) == 0
                ).OnlyEnforceIf([start_work, missing])
                model.Add(
                    sum(schedule[(t_next, s)] for s in range(1, nb_shift + 1)) >= 1
                ).OnlyEnforceIf([start_work, missing.Not()])
                model.Add(missing == 0).OnlyEnforceIf(start_work.Not())
                penalties.append(W_MIN_WORK * missing)

    model.Minimize(sum(penalties))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds  = time_limit
    solver.parameters.num_search_workers   = 4
    solver.parameters.log_search_progress  = False

    status = solver.Solve(model)
    #print(f"solver status: {status}")

    if status in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
        return {(t, s): int(solver.Value(schedule[(t, s)]))
                for t in range(dim)
                for s in range(nb_shift + 1)}
    return None
