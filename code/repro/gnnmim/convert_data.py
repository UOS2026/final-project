"""Load the authors' air / electric / tadpole / synthetic .pt files SAFELY and re-save the arrays as .npz.

Only torch.load(..., weights_only=True) is used, with the four torch_geometric storage classes that the static scan
(inspect_pt.py) found allow-listed via torch.serialization.add_safe_globals. Nothing else is unpickled.
Output: <out_dir>/<name>.npz with x (float32), y (int64), edge_index (int64) and any other tensor attributes.
Usage: python -I convert_data.py <in_dir> <out_dir>
"""
import os
import sys

import numpy as np
import torch
from torch_geometric.data.data import Data, DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage

torch.serialization.add_safe_globals([Data, DataEdgeAttr, DataTensorAttr, GlobalStorage])


def main(src, dst):
    os.makedirs(dst, exist_ok=True)
    for name in ('air', 'electric', 'tadpole', 'synthetic'):
        try:
            d = torch.load(os.path.join(src, f'{name}.pt'), weights_only=True, map_location='cpu')
        except Exception as e:  # noqa: BLE001
            print(name, 'NOT LOADED:', type(e).__name__, str(e)[:300])
            continue
        arrs = {}
        for k in d.keys():
            v = d[k]
            if torch.is_tensor(v):
                if v.is_sparse:
                    v = v.coalesce()
                    arrs[k + '_sparse_idx'] = v.indices().numpy()
                    arrs[k + '_sparse_val'] = v.values().numpy()
                    continue
                arrs[k] = v.numpy()
            else:
                print('   non-tensor attr', k, type(v).__name__, str(v)[:80])
        np.savez(os.path.join(dst, f'{name}.npz'), **arrs)
        x, y, ei = arrs['x'], arrs['y'], arrs['edge_index']
        print(f'{name}: x {x.shape} {x.dtype} nan {np.isnan(x).mean():.3f} | y {np.bincount(y.astype(int))} '
              f'| edges {ei.shape} | keys {sorted(arrs)}')
        print('   x mean', np.round(np.nanmean(x, 0), 3), 'sd', np.round(np.nanstd(x, 0), 3))
        s = set(map(tuple, ei.T.tolist()))
        sym = all((b, a) in s for a, b in list(s)[:5000])
        print('   self loops', int((ei[0] == ei[1]).sum()), 'symmetric', sym, 'deg mean',
              np.bincount(ei[0], minlength=len(x)).mean().round(2), 'deg min',
              np.bincount(ei[0], minlength=len(x)).min(), 'zero-frac', (x == 0).mean().round(3))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
