"""Offline calibration of the best-region assignment regularisation on dumped composite inputs (development tool).

Measures, for each (lambda, min_region_cells) setting: label components, single-cell islands, seam length (cell edges
with a label change), and the retained quality fraction sum(Q[label]) / sum(max Q). The trade-off is fewer
processing transitions against keeping locally clearer sources.
Usage: uv run python tools/composite_calibration.py <composite_inputs.npz>
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from iris_core.composite import assign  # noqa: E402
from iris_core.evidence import source_state  # noqa: E402

d = np.load(sys.argv[1])
q, cell_mean, unc, ref_i = d["q"], d["cell_mean"], d["unc"], int(d["ref_i"])
selected = d["selected"].tolist()
qmax = np.where(np.isfinite(q), q, -np.inf).max(axis=0)
rows = []
for lam in (0.08, 0.15, 0.25, 0.40):
    for min_cells in (1, 4, 9):
        labels, log = assign(q.copy(), selected, cell_mean, ref_i, unc, lam=lam, min_region_cells=min_cells)
        comps = sum(cv2.connectedComponents((labels == lab).astype(np.uint8), connectivity=4)[0] - 1
                    for lab in np.unique(labels) if lab >= 0)
        sizes = []
        for lab in np.unique(labels):
            if lab < 0:
                continue
            n, cc = cv2.connectedComponents((labels == lab).astype(np.uint8), connectivity=4)
            sizes += [int((cc == k).sum()) for k in range(1, n)]
        seams = int((labels[:, 1:] != labels[:, :-1]).sum() + (labels[1:, :] != labels[:-1, :]).sum())
        got = np.take_along_axis(q, labels[None], 0)[0]
        fin = np.isfinite(qmax)
        retained = float(got[fin].sum() / qmax[fin].sum())
        rows.append(dict(lam=lam, min_region_cells=min_cells, components=comps, islands_1cell=sum(s == 1 for s in sizes),
                         components_lt4=sum(s < 4 for s in sizes), seam_edges=seams, retained_quality=round(retained, 4),
                         reference_share=round(float(np.mean(labels == ref_i)), 3), islands_merged=log["islands_merged"]))
        print(rows[-1])
out = Path(sys.argv[1]).with_name("composite_calibration.json")
out.write_text(json.dumps({"source_state": source_state(), "rows": rows}, indent=1), encoding="utf-8")
