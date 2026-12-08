import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from abide_lab import *
df = load_raw(sys.argv[1])
X, y = preprocess_baseline(df)
print('X', X.shape, 'observed %.3f' % X.notna().to_numpy().mean(), 'ASD', y.sum(), 'TC', (1-y).sum())
t = time.time()
rows = [run_one(X, y, s, 'mlp', {}, 'zero', evaluate_test=True) for s in range(5)]
print(pd.DataFrame(rows).round(3).to_string(index=False)); print(summarize(rows)); print('sec', time.time()-t)
