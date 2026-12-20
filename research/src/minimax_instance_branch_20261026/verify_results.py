"""Independently verify native-pixel scoring and report artifacts."""
from pathlib import Path
import json
import re

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

HOME = Path(__file__).resolve().parent
ROOT = Path('@ROOT@/data/minimax_instance_branch_20261026')
DATA = Path('@ROOT@/data/minimax_people_transfer_20261025')
metrics = json.loads((HOME / 'metrics.json').read_text())
checked = 0
seen = set()
for row in metrics['frames']:
    key = row['scene'], row['scope'], row['method']
    if key in seen:
        continue
    seen.add(key)
    gt = np.array(Image.open(DATA / 'annotations/labels' / row['clip'] / f'f{row["frame"]:03d}_instance.png'))
    with np.load(ROOT / 'predictions' / f'{row["index"]:03d}.npz') as arrays:
        pred = arrays[row['scope'] + '_' + row['method']].repeat(8, 0).repeat(8, 1)
    valid = gt != 65535
    gt_ids = [i for i in np.unique(gt) if 0 < i < 65535]
    pred_ids = [i for i in np.unique(pred[valid]) if i > 0]
    ious = np.zeros((len(gt_ids), len(pred_ids)))
    for i, gid in enumerate(gt_ids):
        a = gt == gid
        for j, pid in enumerate(pred_ids):
            b = (pred == pid) & valid
            ious[i, j] = (a & b).sum() / (a | b).sum()
    rr, cc = linear_sum_assignment(-ious)
    matches = ious[rr, cc]
    matches = matches[matches > .5]
    assert row['tp'] == len(matches)
    assert row['fp'] == len(pred_ids) - len(matches)
    assert row['fn'] == len(gt_ids) - len(matches)
    assert np.isclose(row['sum_matched_iou'], matches.sum(), atol=1e-12)
    checked += 1
report = (HOME / 'FINDINGS_ZH.md').read_text()
for link in re.findall(r'\]\(([^)]+)\)', report):
    assert (HOME / link).exists(), link
images = list((HOME / 'figures').glob('*.png'))
assert len(images) == 40
for path in images:
    with Image.open(path) as image:
        image.verify()
result = {'native_pixel_cases_checked': checked, 'pngs_verified': len(images), 'report_links_exist': True}
(HOME / 'artifact_validation.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result))
