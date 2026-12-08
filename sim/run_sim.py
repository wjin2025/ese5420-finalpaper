"""Run the simulated panel: independent replications, appended to a CSV after every replication (resumable)."""
import os, sys, time
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simpanel as sp

OUT = sys.argv[1] if len(sys.argv) > 1 else 'sim_results.csv'
PLAN = [  # (gamma, models, replications): main design first, then the no-shock control, then the dose-response
    (0.30, ['logistic', 'mlp', 'lightgbm'], 100),
    (0.00, ['logistic', 'mlp', 'lightgbm'], 50),
    (0.15, ['logistic', 'mlp'], 50),
    (0.45, ['logistic', 'mlp'], 50),
]
ref = sp.reference_sample()
done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=['rep', 'gamma', 'model'])
for gamma, models, reps in PLAN:
    for rep in range(reps):
        if ((done['gamma'] == gamma) & (done['rep'] == rep)).any():
            continue
        t = time.time()
        rows = pd.DataFrame(sp.replicate(rep, gamma, models, ref))
        rows.to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False)
        print(f'gamma={gamma} rep={rep} {time.time() - t:.0f}s', flush=True)
print('done', flush=True)
