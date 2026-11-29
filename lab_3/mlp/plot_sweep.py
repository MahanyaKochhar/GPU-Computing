#!/usr/bin/env python3
"""Plot the measured median of each accepted final-kernel sweep configuration."""
import csv
import os
from pathlib import Path
import re
import sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/lab3-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(sys.argv[1])
with (root / 'summary.csv').open() as file:
    rows = [r for r in csv.DictReader(file) if r['phase'] == 'sweep']
if len(rows) < 12:
    raise SystemExit('The sweep requires at least 12 accepted combinations.')
tiles = sorted({int(r['tile']) for r in rows})
factors = sorted({int(r['coarsen']) for r in rows})
values = np.full((len(tiles), len(factors)), np.nan)
for row in rows:
    values[tiles.index(int(row['tile'])), factors.index(int(row['coarsen']))] = float(row['student_median_ms'])
with (root / 'resources.csv').open() as file:
    unsupported = set()
    for row in csv.DictReader(file):
        if row['phase'] != 'unsupported':
            continue
        probe = root / 'raw' / f"sweep_t{row['tile']}_c{row['coarsen']}_resources.log"
        if probe.exists():
            actual = re.search(r'\[student_config\].* tile=(\d+) coarsen=(\d+)', probe.read_text())
            if actual and actual.groups() != (row['tile'], row['coarsen']):
                continue
        unsupported.add((int(row['tile']), int(row['coarsen'])))
fig, axis = plt.subplots(figsize=(7, 4.5), layout='constrained')
heatmap = axis.imshow(values, cmap='viridis_r', aspect='auto')
axis.set_xticks(range(len(factors)), factors)
axis.set_yticks(range(len(tiles)), tiles)
axis.set(xlabel='Batch-row outputs per thread C', ylabel='Tile width T',
         title='Padded, fused, coarsened MLP kernel: median runtime')
for y, tile in enumerate(tiles):
    for x, factor in enumerate(factors):
        if np.isfinite(values[y, x]):
            axis.text(x, y, f'{values[y,x]:.3f}', ha='center', va='center',
                      bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
        else:
            axis.text(x, y, 'unsupported' if (tile, factor) in unsupported else 'not tested',
                      ha='center', va='center', color='dimgray', fontsize=8)
fig.colorbar(heatmap, ax=axis, label='Median per_iter_ms (five runs; 100 iterations/run)')
fig.savefig(root / 'sweep.png', dpi=200)
plt.close(fig)
