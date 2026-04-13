import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds

df = pd.read_csv("data/2024_whalers_league_final_player_stats.csv")
n = len(df)

# Objective: minimize negative fantasy points (i.e. maximize fp)
c = -df['fp'].values

# All variables are binary (0 or 1)
integrality = np.ones(n)
bounds = Bounds(lb=0, ub=1)

# Build constraint matrix rows and bounds
A_rows = []
lb = []
ub = []

# Position constraints (equality: lb == ub)
for pos, count in [('C', 2), ('F', 4), ('G', 4)]:
    row = (df['position'] == pos).astype(float).values
    A_rows.append(row)
    lb.append(count)
    ub.append(count)

# Budget constraint
A_rows.append(df['dv'].values)
lb.append(0)
ub.append(100.0)

# Team constraints (at most 2 per NBA team)
for team in df['team'].unique():
    row = (df['team'] == team).astype(float).values
    A_rows.append(row)
    lb.append(0)
    ub.append(2)

A = np.array(A_rows)
constraints = LinearConstraint(A, lb, ub)

result = milp(c, constraints=constraints, integrality=integrality, bounds=bounds)

if result.success:
    selected = df[np.round(result.x).astype(bool)]
    print(selected[['name', 'position', 'team', 'dv', 'fp']].to_string())
    print(f"\nTotal FP: {selected['fp'].sum()}")
    print(f"Total DV: {selected['dv'].sum()}")
else:
    print(f"Solver failed: {result.message}")
