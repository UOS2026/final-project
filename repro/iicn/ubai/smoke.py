"""Smoke test: one IICN / PlainMLP fit on mammo and on ABIDE seed 0 (short schedules)."""
import os, sys, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import numpy as np
import torch
torch.set_num_threads(1)
import iicn as I, uci_data as U, run_uci as RU, run_abide as RA
I.CFG_DEFAULT.update(max_iter=600, patience=300)
t = time.time()
r = RU.task(os.path.join(HERE, 'data_uci'), 'mammo', 0, 0, 'iicn', 0, 0)
print('mammo iicn', r['n_iter'], '%.1fs' % r['sec'], r['p_te'][:3])
r2 = RU.task(os.path.join(HERE, 'data_uci'), 'mammo', 0, 0, 'mean', 0, 0)
print('mammo mean', r2['n_iter'], '%.1fs' % r2['sec'])
df = RU.summarise([r, r2], os.path.join(HERE, 'data_uci'))
print(df.T)
P = RA.prepare(sys.argv[1], sys.argv[2], 0, 'F4h')
print('F4h', P['n_feat'], P['comp_tr'], P['comp_va'], np.isnan(P['mean'][P['tr']]).sum(), np.isnan(P['miceclip'][P['va']]).sum())
for m, ci, prot in [('iicn', 0, 'kfold'), ('iicn', 0, 'full'), ('miceclip', 0, 'kfold')]:
    o = RA.task(P, m, ci, prot, 0)
    print(m, prot, o['n_iter'], '%.1fs' % o['sec'], o['p_va'][:4])
print('total %.0fs' % (time.time() - t))
