
from a_reader import Instance
import numpy as np


# ===================
# aux functions
# ================

def get_slot_value(solution, global_idx, instance):
    """get the shift assigned to a slot (handles cyclic wrap-around)"""
    total_slots = instance.nb_of_employees * instance.sched_len
    idx = global_idx % total_slots # -> true index 
    #print(idx)
    #  global_idx -> (emp, day)
    emp = idx // instance.sched_len
    day = idx % instance.sched_len
    t = emp * instance.sched_len + day  # linear idx 

    # returns theshift taht is assigned to the slot

    for s in range(instance.nb_of_shift + 1): # +1 for day off 
        if solution.get((t, s), 0) == 1: # only one shift is supposed to be 1 for a day 
            return s

    return None  # err : no assigned shift 


def slot_to_emp_day(global_idx, instance):
    """ Converts global idx into (employee,day)   """
    total_slots = instance.nb_of_employees * instance.sched_len
    idx = global_idx % total_slots
    emp = idx // instance.sched_len
    day = idx % instance.sched_len
    return emp, day


# ==================
# check constraints 
# ==================

def check_one_shift_per_slot(solution, instance):
    """check that exactly 1 shift is assigned per slot"""
    violations = 0
    for emp in range(instance.nb_of_employees):
        for day in range(instance.sched_len):
            t = emp * instance.sched_len + day
            total = sum(solution.get((t, s), 0) for s in range(instance.nb_of_shift + 1))
            if total != 1:
                violations += 1
    return violations


def check_max_blocks_cyclic(solution, instance):
    """check max consecutive blocks per shift using sliding window"""

    violations = 0
    total_slots = instance.nb_of_employees * instance.sched_len

    for s in range(instance.nb_of_shift + 1):
        max_b = instance.all_max_block[s]

        # check each window (max_b + 1)
        for start_idx in range(total_slots):
            count = 0
            for k in range(max_b + 1):
                shift = get_slot_value(solution, start_idx + k, instance)
                if shift == s:
                    count += 1

            if count > max_b:
                violations += 1

    return violations


def check_max_work_block_cyclic(solution, instance):
    """check max consecutive working days"""
    violations = 0
    total_slots = instance.nb_of_employees * instance.sched_len
    max_w = instance.max_len_work_block

    # each window of size (max_w + 1)
    for start_idx in range(total_slots):
        work_count = 0
        for k in range(max_w + 1):
            shift = get_slot_value(solution, start_idx + k, instance)
            if shift is not None and shift > 0:  # working shift : shift >0
                work_count += 1

        if work_count > max_w:
            violations += 1

    return violations


def check_forbidden_sequences_cyclic(solution, instance):
    """check for forbidden shift sequences (length 2 or 3)"""
    violations = 0
    total_slots = instance.nb_of_employees * instance.sched_len

    for forbidden in instance.restricted_shifts:
        L = len(forbidden)

        # check each possible starting position in the overview
        for start_idx in range(total_slots):
            match = True
            for k in range(L):
                shift = get_slot_value(solution, start_idx + k, instance)
                if shift != forbidden[k]:
                    match = False
                    break

            if match:
                violations += 1

    return violations



def check_coverage(solution, instance):
    """sum of |actual - required| for each day/shift in R_matrix"""
    violations = 0

    for day in range(instance.sched_len):
        for shift in range(1, instance.nb_of_shift + 1):
            required = instance.R_matrix[shift - 1, day]
            actual = sum(
                solution.get((emp * instance.sched_len + day, shift), 0)
                for emp in range(instance.nb_of_employees)
            )
            violations += abs(required - actual)

    return violations


def check_min_blocks_no_dup(solution, instance):
    """penalty for blocks shorter than min_block (per shift), no duplicates"""
    violations = 0
    total_slots = instance.nb_of_employees * instance.sched_len

    for s in range(instance.nb_of_shift + 1):
        min_b = instance.all_min_block[s]
        if min_b <= 1:
            continue

        # Detect all block for shift s
        visited = [False] * total_slots

        for start_idx in range(total_slots):
            if visited[start_idx]:
                continue

            shift = get_slot_value(solution, start_idx, instance)
            if shift != s:
                continue

            # find length of the block
            block_len = 0
            idx = start_idx
            while block_len < total_slots:  
                shift = get_slot_value(solution, idx, instance)
                if shift != s:
                    break
                visited[idx % total_slots] = True
                block_len += 1
                idx += 1

                #if we reach start point : we found a block
                if idx % total_slots == start_idx:
                    break

            # check if the block is too short 
            if block_len < min_b:
                violations += (min_b - block_len)

    return violations


def check_min_work_blocks_no_dup(solution, instance):
    """
    same idea than above with minimum of consecutive working shift 
    """
    violations = 0
    total_slots = instance.nb_of_employees * instance.sched_len
    min_w = instance.min_len_work_block

    if min_w <= 1:
        return 0

    # detect working blocks 
    visited = [False] * total_slots

    for start_idx in range(total_slots):
        if visited[start_idx]:
            continue

        shift = get_slot_value(solution, start_idx, instance)
        if shift is None or shift == 0:  # not a working day
            continue

        # find length of the block 
        block_len = 0
        idx = start_idx
        while block_len < total_slots: 
            shift = get_slot_value(solution, idx, instance)
            if shift is None or shift == 0:
                break
            visited[idx % total_slots] = True
            block_len += 1
            idx += 1

            #if we reach start point : we found a block
            if idx % total_slots == start_idx:
                break

        # check if block is too short 
        if block_len < min_w:
            violations += (min_w - block_len)

    return violations


# ==============
# evaluation function 
# ====================

def evaluate_solution_v2(solution, instance):
    """weighted cost: 1shift/slot=1000, forbidden=200, max_block=150, min_block=30, coverage=10"""
    cost = 0

    
    viol_c1 = check_one_shift_per_slot(solution, instance)
    cost += viol_c1 * 1000

    # if c1 violated, no sense 
    if viol_c1 > 0:
        return cost

    viol_h3 = check_forbidden_sequences_cyclic(solution, instance)
    cost += viol_h3 * 200

    viol_h1 = check_max_blocks_cyclic(solution, instance)
    cost += viol_h1 * 150

    viol_h2 = check_max_work_block_cyclic(solution, instance)
    cost += viol_h2 * 150

    viol_s2 = check_min_blocks_no_dup(solution, instance)
    cost += viol_s2 * 30

    viol_s3 = check_min_work_blocks_no_dup(solution, instance)
    cost += viol_s3 * 30

    viol_s1 = check_coverage(solution, instance)
    cost += viol_s1 * 10

    return cost

# previous version 
def evaluate_solution(solution, instance):
    return evaluate_solution_v2(solution, instance)

def evaluate_solution_v2_detailed(solution, instance):
    """same as evaluate_solution_v2 but returns (cost, violations_dict)"""
    violations = {
        'one_shift_per_slot': 0,
        'max_blocks': 0,
        'max_work_blocks': 0,
        'forbidden_sequences': 0,
        'coverage': 0,
        'min_blocks': 0,
        'min_work_blocks': 0
    }


    violations['one_shift_per_slot'] = check_one_shift_per_slot(solution, instance)

    if violations['one_shift_per_slot'] > 0:
        cost = violations['one_shift_per_slot'] * 1000
        return cost, violations

    violations['max_blocks'] = check_max_blocks_cyclic(solution, instance)
    violations['max_work_blocks'] = check_max_work_block_cyclic(solution, instance)
    violations['forbidden_sequences'] = check_forbidden_sequences_cyclic(solution, instance)


    violations['coverage'] = check_coverage(solution, instance)
    violations['min_blocks'] = check_min_blocks_no_dup(solution, instance)
    violations['min_work_blocks'] = check_min_work_blocks_no_dup(solution, instance)

 
    cost = (
        violations['one_shift_per_slot'] * 1000 +
        violations['forbidden_sequences'] * 200 +
        violations['max_blocks'] * 150 +
        violations['max_work_blocks'] * 150 +
        violations['min_blocks'] * 30 +
        violations['min_work_blocks'] * 30 +
        violations['coverage'] * 10
    )

    return cost, violations


# =============
# greedy function 
# ===========
def greedy_with_memory(instance, randomness=0.0):
    """
   simple greedy + "keeps work_count in memory"

    """

    dim = instance.sched_len * instance.nb_of_employees
    solution = {(t, s): 0 for t in range(dim) for s in range(instance.nb_of_shift + 1)}

    # counts nb of working days per employees 
    work_count = np.zeros(instance.nb_of_employees, dtype=int)

    for day in range(instance.sched_len):

        # sort employees by workload + randomness
        employees = list(range(instance.nb_of_employees))
        if randomness > 0:
            # add noise for avoiding taking the same order each time 
            employees.sort(key=lambda e: work_count[e] + np.random.uniform(-randomness, randomness))
        else:
            employees.sort(key=lambda e: work_count[e])

        for shift in range(1, instance.nb_of_shift + 1):
            needed = instance.R_matrix[shift - 1, day]
            assigned = 0

            for emp in employees:
                if assigned >= needed:
                    break

                t = emp * instance.sched_len + day

                # if not assigned to the shift 
                if sum(solution[(t, s)] for s in range(instance.nb_of_shift + 1)) == 0:
                    solution[(t, shift)] = 1
                    work_count[emp] += 1
                    assigned += 1

        # remaining days = Off
        for emp in range(instance.nb_of_employees):
            t = emp * instance.sched_len + day
            if sum(solution[(t, s)] for s in range(instance.nb_of_shift + 1)) == 0:
                solution[(t, 0)] = 1

    return solution


