"""Re-score the archived COMP4221 results locally. No network, model or GPU."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from math import isclose
from pathlib import Path
from statistics import mean
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
REC = ROOT / 'records'
SRC = ROOT / 'research/src'
PEOPLE = ROOT / 'research/data/minimax_people_transfer_20261025'
DOSE = SRC / 'minimax_kv_dose_20261027'
sys.path.insert(0, str(SRC / 'minimax_instance_branch_20261026'))
from instance_utils import aggregate, match_stats, self_test


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check(value, expected):
    if isinstance(expected, float):
        ok = value is not None and isclose(value, expected, abs_tol=1e-7)
    else:
        ok = value == expected
    if not ok:
        raise ValueError(f'Found {value}, expected {expected}')


def foreground():
    print('Table 1 | mean per-video IoU (raw, centered)')
    splits = read(REC / 'foreground/splits.json')
    manifest = read(PEOPLE / 'annotations/manifest.json')['frames']
    check(len(manifest), 590)
    for fold, split in splits.items():
        ids = sum(split.values(), [])
        check(len(ids), len(set(ids)))
        check(set(ids) <= {r['clip'] for r in manifest}, True)
        scores = []
        for mode in ['raw', 'frame_centered']:
            data = read(REC / 'foreground/runs' / fold / mode / 'metrics.json')
            totals = defaultdict(lambda: np.zeros(4, dtype=np.int64))
            for row in data['frames']:
                clip = row['clip']
                path = PEOPLE / 'annotations/labels' / clip / f"f{row['frame']:03d}_person.png"
                check(sha256(path.read_bytes()).hexdigest(), row['label_sha256'])
                totals[clip] += row['counts']
            check(set(totals), set(split['test']))
            check(len(data['frames']), len(totals)*5)
            iou = mean(tp/(tp+fp+fn) for tp, fp, fn, _ in totals.values() if tp+fn)
            check(iou, data['summary'][0]['person_iou'])
            scores.append(f'{iou:.2%}')
        print(fold, *scores)
    return set(splits['standard']['test'])


def instances():
    print('\nTable 2 | PQ, TP/FP/FN, nearby merges')
    self_test()
    folder = REC / 'instance'
    rows = defaultdict(list)
    for path in sorted((folder / 'truth').glob('*.npz')):
        with np.load(path, allow_pickle=False) as truth, np.load(
                folder / 'predictions' / path.name, allow_pickle=False) as preds:
            for key in preds.files:
                rows[key].append(match_stats(preds[key], truth['counts'], truth['valid'], truth['ids']))
    for ref in read(folder / 'metrics.json')['summary']:
        if ref['scene'] != 'all':
            continue
        key = ref['scope'] + '_' + ref['method']
        check(len(rows[key]), 100)
        s = aggregate(rows[key])
        for name in ('tp', 'fp', 'fn', 'sum_matched_iou', 'pq', 'adjacent_pairs', 'adjacent_merged_pairs'):
            check(s[name], ref[name])
        print(key, f"{s['pq']:.2%}", s['tp'], s['fp'], s['fn'],
              f"{s['adjacent_merged_pairs']}/{s['adjacent_pairs']}")


def retrieval(test, external):
    print('\nTable 3 | annotated adjacent, annotated endpoints, predicted adjacent (credit/eligible)')
    data = read(REC / 'temporal/retrieval.json')
    for label, records, summary in [
        ('standard', [r for r in data['records'] if r['clip'] in test], data['test']),
        ('crossing', external['matches'], external['summary'])]:
        print(label)
        for rep in ['raw', 'frame_centered', 'standardized', 'embedding8', 'rgb_hist', 'position']:
            scores = []
            for scope, interval in [('gt','adjacent'), ('gt','first_last'), ('pred','adjacent')]:
                def selected(r):
                    return (r['representation'], r['scope'], r['interval']) == (rep, scope, interval)
                batch = list(filter(selected, records))
                ref, = [r for r in summary if r['scene'] == 'all' and selected(r)]
                score = sum((r['credit'] or 0) for r in batch)
                usable = sum(r['usable'] for r in batch)
                check((len(batch), score, usable), (ref['expected'], ref['credit'], ref['usable']))
                scores.append(f'{score:g}/{len(batch)}')
            print(rep, *scores, f'({usable} predicted pairs usable)')


def rescore(clip):
    pairs = Counter()
    previous = {}
    s = Counter(gt_instances=clip['gt_instances'])
    for frame in clip['frames']:
        current = {}
        for obs in frame['observations']:
            s['pred_instances'] += 1
            gt, tid = obs['ground_truth_for_evaluation_only'], obs['track_id']
            if gt is None:
                continue
            pairs[gt, tid] += 1
            current[gt] = tid
            if gt in previous:
                s['switch_opportunities'] += 1
                s['switches'] += int(previous[gt] != tid)
        previous = current
    if pairs:
        ids, tracks = zip(*pairs)
        matrix = np.array([[pairs[i,j] for j in sorted(set(tracks))] for i in sorted(set(ids))])
        s['idtp'] = int(matrix[linear_sum_assignment(-matrix)].sum())
    s['idfn'] = s['gt_instances'] - s['idtp']
    s['idfp'] = s['pred_instances'] - s['idtp']
    for key in ('idtp','idfn','idfp','switches','switch_opportunities'):
        check(s[key], clip[key])
    return s


def tracking(test, external):
    print('\nTable 4 | IDTP, IDF1, switches/opportunities, IDTP by scene')
    folder = REC / 'temporal'
    standard = read(folder / 'tracking.json')
    other = [read(p) for p in sorted((folder / 'tracks').glob('external_*.json'))]
    for label, clips, refs in [('standard', standard['clips'], standard['summary']),
                               ('crossing', other, external['tracking'])]:
        for ref in refs:
            counts = Counter()
            scenes = Counter()
            group = [c for c in clips if c['method'] == ref['method']]
            if label == 'standard':
                check({r['clip'] for r in group}, test)
            else:
                check(len(group), 2)
            for clip in group:
                result = rescore(clip)
                if clip['clip'] == '03_occlusion_s250117':
                    print('Clip 03', ref['method'], 'IDTP', result['idtp'], 'of', result['gt_instances'],
                          'switches', result['switches'])
                counts.update(result)
                scenes[clip.get('scene', label)] += result['idtp']
            counts['idf1'] = 2*counts['idtp']/(counts['gt_instances']+counts['pred_instances'])
            for k in ref:
                if k != 'method':
                    check(counts[k], ref[k])
            print(label, ref['method'], counts['idtp'], f"{counts['idf1']:.2%}",
                  f"{counts['switches']}/{counts['switch_opportunities']}", dict(sorted(scenes.items())))


def intervention():
    print('\nTable A2 | token selection and mean video attention over all ranks, layers and steps')
    source = read(SRC / 'minimax_kv_memory_20261027/protocol.json')
    clean = read(DOSE / 'clean_memory_protocol.json')
    keep = []
    for n, (idx, label) in enumerate(zip(source['generated_grid_flat_indices'], source['person_labels'])):
        x, y = (idx % 42 + .5)/42, ((idx//42) % 24 + .5)/24
        if label == 1 or (label == 2 and .32 <= x <= .60 and y >= .35):
            keep.append(n)
    check(keep, clean['indices_in_original_bank'])
    print(len(source['person_labels']), '->', len(keep), dict(Counter(source['person_labels'][i] for i in keep)))
    plans = {a['name']: a for p in sorted(DOSE.glob('round?.json')) for w in read(p)['workers'] for a in w}
    data = read(REC / 'intervention/all_results.json')
    check(set(plans), set(data['variants']))
    fixes = []
    for name, result in data['variants'].items():
        plan = plans[name]
        rows = read(REC / 'intervention/reads' / (name+'.json'))
        mass = 'off'
        if plan['mode'] == 'inject':
            want = product(range(4), plan.get('layers', [24]), plan['steps'])
            check(Counter((r['rank'], r['layer'], r['step']) for r in rows), Counter(want))
            check({r['bias'] for r in rows}, {plan['bias']})
            value = mean(r['mean_mass_video'] for r in rows)
            check(value, result['mean_video_memory_mass'])
            mass = f'{value:.2%}'
        else:
            check(rows, [])
        review = data['visual_reviews'][name]
        if review['repair']:
            fixes.append(name)
        print(name, mass, review['red'], review['blue'])
    print('Full repairs per archived visual review:', fixes)


def propagation():
    rows = read(REC / 'temporal/propagation.json')
    print('Appendix B | visible IoU, invisible false-label pixels')
    for mode in ['anchor', 'queue']:
        items = [i for r in rows if r['mode'] == mode for f in r['frames'] for i in f['instances']]
        visible = [i['iou'] for i in items if i['visible_gt']]
        absent = [i['pred_area'] for i in items if not i['visible_gt']]
        check((len(visible), len(absent)), (136, 8))
        print(mode, f'{mean(visible):.2%}', sum(absent))


def compute():
    times = read(REC / 'seconds.json')
    target = dict(times['vehicle'])
    target.pop('source_multi_raw')
    for label, runs in [('primary',times['primary']), ('expansion',times['expansion']), ('exits',target)]:
        print(label, len(runs), 'jobs, estimated GPU-hours', round(sum(runs.values())*4/3600, 2))
    epochs = read(REC / 'instance/history.json')
    fg = [r for p in (REC / 'foreground/runs').glob('*/*/history.json') for r in read(p)]
    print('Foreground series seconds, peak GiB:', read(REC / 'foreground/training_complete.json')['seconds'],
          max(r['peak_gpu_gib'] for r in fg))
    print('Instance elapsed seconds, peak GiB:', epochs[-1]['seconds'],
          max(r['peak_gpu_gib'] for r in epochs))


if __name__ == '__main__':
    test = foreground()
    instances()
    external = read(REC / 'temporal/external_results.json')
    retrieval(test, external)
    tracking(test, external)
    intervention()
    propagation()
    compute()
    print('All comparisons passed.')
