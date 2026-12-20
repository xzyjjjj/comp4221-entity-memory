"""Independently audit saved metrics, source integrity, and report artifacts."""
import hashlib
import itertools
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
from common import HOME, OUT, save, synthetic_checks


def load(path):
    return json.loads(Path(path).read_text())


protocol = load(HOME / 'protocol.json')
for path, expected in protocol['checkpoints'].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected
for a, b in itertools.combinations(protocol['split'].values(), 2):
    assert not set(a) & set(b)

checked = 0
for path in sorted((HOME / 'frames').glob('*.json')):
    frame = load(path)
    if not frame['has_gt']:
        continue
    gt = np.asarray(Image.open(frame['gt_path']))
    pred = np.load(OUT / 'frames' / (frame['key'] + '.npz'))['pred']
    pred = np.asarray(Image.fromarray(pred.astype(np.int32)).resize((gt.shape[1], gt.shape[0]), Image.Resampling.NEAREST))
    valid = gt != 65535
    matched = {}
    for gid in np.unique(gt):
        if gid in (0, 65535):
            continue
        for pid in np.unique(pred):
            if pid == 0:
                continue
            a, b = gt == gid, (pred == pid) & valid
            iou = np.count_nonzero(a & b) / np.count_nonzero(a | b)
            if iou > .5:
                matched[str(int(pid))] = int(gid)
    assert matched == frame['pred_to_gt'], (path, matched, frame['pred_to_gt'])
    checked += 1

propagation_checked = 0
metadata = {load(p)['key']: load(p) for p in (HOME / 'frames').glob('*.json')}
car = load(HOME / 'car_results.json')
metadata.update({f['key']: f for f in car['all_frames']})
jobs = [(p, p['clip']) for p in load(HOME / 'propagation.json')]
jobs += [(p, 'car') for p in car['propagation']]
for result, prefix in jobs:
    for row in result['frames']:
        if not row['has_gt']:
            continue
        gt = np.asarray(Image.open(metadata[row['key']]['gt_path']))
        grid = np.load(OUT / 'propagation' / f'{prefix}_{result["mode"]}_{row["key"]}.npy')
        pred = np.asarray(Image.fromarray(grid.astype(np.int32)).resize((gt.shape[1], gt.shape[0]), Image.Resampling.NEAREST))
        for score in row['instances']:
            a, b = gt == score['id'], (pred == score['id']) & (gt != 65535)
            union = np.count_nonzero(a | b)
            iou = np.count_nonzero(a & b) / union if union else None
            assert iou == score['iou']
            assert np.count_nonzero(b) == score['pred_area']
            propagation_checked += 1

tracks_checked = 0
for path in (HOME / 'tracks').glob('*.json'):
    if path.name.startswith('car_'):
        continue
    result = load(path)
    pairs = Counter((o['ground_truth_for_evaluation_only'], o['track_id'])
                    for f in result['frames'] for o in f['observations']
                    if o['ground_truth_for_evaluation_only'] is not None)
    gids = sorted({g for g, t in pairs})
    tids = sorted({t for g, t in pairs})
    # Brute force the small identity set independently of the evaluator's Hungarian solver.
    candidates = tids + [None] * len(gids)
    best = max((sum(pairs.get((g, t), 0) for g, t in zip(gids, assignment))
                for assignment in itertools.permutations(candidates, len(gids))), default=0)
    assert best == result['idtp'], path
    assert result['idfp'] == result['pred_instances'] - best
    assert result['idfn'] == result['gt_instances'] - best
    tracks_checked += 1

banks = load(HOME / 'memory_persistence.json')
assert len(banks) == 23
for bank in banks:
    arrays = np.load(bank['memory_file'])
    assert np.isfinite(arrays['vectors']).all()
    assert bank['replay_assignments_equal']

synthetic_checks()
images = list((HOME / 'figures').glob('*.png'))
for path in images:
    with Image.open(path) as im:
        im.verify()
for name in ['FINDINGS_ZH.md', 'EXTERNAL_CROSSING_ZH.md']:
    for target in re.findall(r'\]\(([^)]+)\)', (HOME / name).read_text()):
        if not target.startswith('https://'):
            assert (HOME / target).exists(), target
assert not list(HOME.glob('*.html'))
save('final_verification.json', {'checkpoints_unchanged': True, 'splits_disjoint': True,
     'native_pixel_region_matches_verified': checked, 'independent_track_scores_verified': tracks_checked,
     'memory_banks_verified': len(banks), 'native_pixel_propagation_scores_verified': propagation_checked,
     'decoded_pngs': len(images), 'report_links_valid': True,
     'synthetic_swap_and_occlusion': True})
save('complete.json', {'status': 'complete', 'main_report': str(HOME / 'FINDINGS_ZH.md'),
     'external_report': str(HOME / 'EXTERNAL_CROSSING_ZH.md'), 'verification': 'final_verification.json'})
print('VERIFIED', checked, 'region frames;', tracks_checked, 'tracks;', len(images), 'images')
