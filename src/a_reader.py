"""
reads instance files and stores all constraints and parameters
"""

import numpy as np

letter_to_idx = {"-": 0, "O": 0, "D": 1, "A": 2, "N": 3}
SHIFT_MAP = {0: '-', 1: 'D', 2: 'A', 3: 'N'}

class Instance:
    def __init__(self, file_path):
        self.file_path = file_path
        self.sched_len = None
        self.nb_of_employees = None
        self.nb_of_shift = None
        self.R_matrix = None
        self.shift_names = []
        self.shift_start = []
        self.shift_length = []
        self.shift_min_block = []
        self.shift_max_block = []
        self.min_len_do_block = None
        self.max_len_do_block = None
        self.min_len_work_block = None
        self.max_len_work_block = None
        self.NrSequencesOfLength2 = 0
        self.NrSequencesOfLength3 = 0
        self.restricted_shifts = []
        self.all_min_block = []
        self.all_max_block = []

    def read_instance(self):
        with open(self.file_path, encoding='utf-8') as f:
            lines = [line.strip() for line in f.readlines()]

        for i in range(len(lines)):
            line = lines[i].strip()
            if line == '#Length of the schedule':
                self.sched_len = int(lines[i + 1])
            elif line == '#Number of Employees':
                self.nb_of_employees = int(lines[i + 1])
            elif line in ['#Number of Shifts', '##Number of Shifts']:
                self.nb_of_shift = int(lines[i + 1])
            elif line == '# Temporal Requirements Matrix':
                self.R_matrix = []
                for j in range(self.nb_of_shift):
                    row = [int(x) for x in lines[i + 1 + j].split()]
                    self.R_matrix.append(row)
                self.R_matrix = np.array(self.R_matrix)
            elif line == '#ShiftName, Start, Length, Name, MinlengthOfBlocks, MaxLengthOfBlocks':
                for j in range(self.nb_of_shift):
                    vals = lines[i + 1 + j].split()
                    self.shift_names.append(letter_to_idx.get(vals[0], vals[0]))
                    self.shift_start.append(int(vals[1]))
                    self.shift_length.append(int(vals[2]))
                    self.shift_min_block.append(int(vals[3]))
                    self.shift_max_block.append(int(vals[4]))
            elif line == '# Minimum and maximum length of days-off blocks':
                a, b = lines[i + 1].split()
                self.min_len_do_block = int(a)
                self.max_len_do_block = int(b)
            elif line == '# Minimum and maximum length of work blocks':
                a, b = lines[i + 1].split()
                self.min_len_work_block = int(a)
                self.max_len_work_block = int(b)
            elif '# Number of not allowed shift sequences' in line:
                a, b = lines[i + 1].split()
                self.NrSequencesOfLength2 = int(a)
                self.NrSequencesOfLength3 = int(b)
            elif line == '# Not allowed shift sequences':
                restricted_shifts_raw = []
                total_nb = self.NrSequencesOfLength2 + self.NrSequencesOfLength3
                for j in range(total_nb):
                    vals = lines[i + 1 + j].split()
                    vals = ["O" if x == "-" else x for x in vals]
                    restricted_shifts_raw.append(vals)
                self.restricted_shifts = [
                    [letter_to_idx[x] for x in seq]
                    for seq in restricted_shifts_raw
                ]

        self.all_min_block = [self.min_len_do_block] + self.shift_min_block
        self.all_max_block = [self.max_len_do_block] +  self.shift_max_block




