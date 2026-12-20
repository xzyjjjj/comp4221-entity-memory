from pathlib import Path
import json
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

HOME = Path(__file__).resolve().parent
OUT = Path('@ROOT@/data/minimax_temporal_memory_20261027')
DATA = Path('@ROOT@/data/minimax_people_transfer_20261025')
READOUT = Path('@ROOT@/data/minimax_person_readout_20261026')
INSTANCE = Path('@ROOT@/data/minimax_instance_branch_20261026')
CAR = Path('@ROOT@/src/minimax_car_hidden_seats')
sys.path.insert(0, '@ROOT@/src/minimax_instance_branch_20261026')
from instance_utils import cells, grid, match_stats, mean_shift, filter_small

REPS = ['raw', 'frame_centered', 'standardized', 'embedding8', 'rgb_hist', 'position']


def save(name, value):
    path = HOME / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def token_weights(weights):
    return weights.reshape(24, 4, 42, 4).sum((1, 3)).reshape(-1)


def geometry(weights):
    ys, xs = np.where(weights > 0)
    if not len(xs):
        return None
    yy, xx = np.indices(weights.shape)
    center = [float(((xx + .5) * weights).sum() / weights.sum() / 168),
              float(((yy + .5) * weights).sum() / weights.sum() / 96)]
    box = [float(xs.min() / 168), float(ys.min() / 96),
           float((xs.max() + 1) / 168), float((ys.max() + 1) / 96)]
    return center, box


def objects(raw, embedding, probability, masks, image, mean, scale):
    result = []
    frame_mean = raw.mean(0)
    for pid, weights in masks:
        if weights.sum() < 128:
            continue
        tw = token_weights(weights)
        vec = (tw @ raw) / tw.sum()
        e = (weights[..., None] * embedding).sum((0, 1)) / weights.sum()
        center, box = geometry(weights)
        selected = (weights >= 32).repeat(8, 0).repeat(8, 1)
        pixels = image[selected]
        if not len(pixels):
            pixels = image[(weights > 0).repeat(8, 0).repeat(8, 1)]
        hist = np.concatenate([np.histogram(pixels[:, c], bins=8, range=(0, 256))[0] for c in range(3)]).astype(np.float32)
        result.append({'id': int(pid), 'center': center, 'box': box, 'area': float(weights.sum()),
                       'confidence': float((probability * weights).sum() / weights.sum()),
                       'vectors': {'raw': vec, 'frame_centered': vec - frame_mean,
                                   'standardized': (vec - mean) / scale, 'embedding8': e,
                                   'rgb_hist': hist, 'position': np.array(center)}})
    return result


def similarities(a, b, rep):
    if not a or not b:
        return np.zeros((len(a), len(b)))
    av = np.stack([x['vectors'][rep] for x in a])
    bv = np.stack([x['vectors'][rep] for x in b])
    return -np.linalg.norm(av[:, None] - bv[None], axis=-1) if rep == 'position' else unit(av) @ unit(bv).T


def retrieval(frames, scope, clip, scene):
    records = []
    pairs = [(i, i + 1, 'adjacent') for i in range(len(frames) - 1)] + [(0, len(frames) - 1, 'first_last')]
    for ai, bi, interval in pairs:
        a, b = frames[ai], frames[bi]
        ga, gb = a['gt'], b['gt']
        if len(gb) < 2:
            continue
        expected = [x['id'] for x in ga if x['id'] in {g['id'] for g in gb}]
        for rep in REPS:
            left, right = a[scope], b[scope]
            sim = similarities(left, right, rep)
            for pid in expected:
                if scope == 'gt':
                    source = next((i for i, x in enumerate(left) if x['id'] == pid), None)
                    target = next((i for i, x in enumerate(right) if x['id'] == pid), None)
                else:
                    source = next((i for i, x in enumerate(left) if a['pred_to_gt'].get(x['id']) == pid), None)
                    target = next((i for i, x in enumerate(right) if b['pred_to_gt'].get(x['id']) == pid), None)
                usable = source is not None and target is not None and len(right) >= 2
                credit, margin, same, other = 0., None, None, None
                if usable:
                    scores = sim[source]
                    ties = np.isclose(scores, scores.max(), atol=1e-7, rtol=0)
                    credit = float(ties[target] / ties.sum())
                    same = float(scores[target])
                    other = float(np.delete(scores, target).max())
                    margin = same - other
                records.append({'clip': clip, 'scene': scene, 'scope': scope, 'representation': rep,
                                'interval': interval, 'from_frame': a['frame'], 'to_frame': b['frame'],
                                'person': pid, 'usable': usable, 'credit': credit, 'margin': margin,
                                'same_score': same, 'best_other_score': other,
                                'chance': 1 / len(right) if usable else None})
    return records


def summarize_retrieval(records):
    out = []
    for scope in ['gt', 'pred']:
        for interval in ['adjacent', 'first_last']:
            for scene in ['all', 'park', 'table', 'sameblue', 'occlusion', 'car']:
                for rep in REPS:
                    rr = [r for r in records if r['scope'] == scope and r['interval'] == interval
                          and r['representation'] == rep and (scene == 'all' or r['scene'] == scene)]
                    if not rr:
                        continue
                    valid = [r for r in rr if r['usable']]
                    credit = sum(r['credit'] for r in valid)
                    out.append({'scope': scope, 'interval': interval, 'scene': scene, 'representation': rep,
                                'expected': len(rr), 'usable': len(valid), 'credit': credit,
                                'conditional_accuracy': credit / len(valid) if valid else None,
                                'end_to_end_accuracy': credit / len(rr),
                                'mean_margin': float(np.mean([r['margin'] for r in valid])) if valid else None,
                                'chance': float(np.mean([r['chance'] for r in valid])) if valid else None})
    return out


def track(frames, rep, method, appearance_gate=.4, position_gate=.25, max_age=5., memory_path=None):
    tracks, result, next_id = {}, [], 1
    for step, frame in enumerate(frames):
        obs = frame['pred']
        active = [tid for tid, t in tracks.items() if frame['time'] - t['last_time'] <= max_age]
        cost = np.full((len(active), len(obs)), 1e5)
        for i, tid in enumerate(active):
            t = tracks[tid]
            for j, o in enumerate(obs):
                distance = np.linalg.norm(np.array(o['center']) - np.array(t['center']))
                if method == 'position':
                    if distance <= position_gate:
                        cost[i, j] = distance
                else:
                    memory = [t['anchor']] if method == 'anchor' else [t['anchor']] + t['recent']
                    affinity = max(float(unit(o['vectors'][rep]) @ unit(v)) for v in memory)
                    if 1 - affinity <= appearance_gate:
                        cost[i, j] = 1 - affinity + .25 * distance
        rr, cc = linear_sum_assignment(cost)
        assigned = {int(c): active[r] for r, c in zip(rr, cc) if cost[r, c] < 1e4}
        observations = []
        for j, o in enumerate(obs):
            fresh = j not in assigned
            if fresh:
                tid = next_id
                next_id += 1
                tracks[tid] = {'anchor': o['vectors'][rep].copy(), 'recent': [],
                               'center': o['center'], 'last_time': frame['time']}
            else:
                tid = assigned[j]
            t = tracks[tid]
            displacement = float(np.linalg.norm(np.array(o['center']) - np.array(t['center'])))
            elapsed = float(frame['time'] - t['last_time'])
            # Memory stores observations; it never replaces a jump with a smooth fabricated position.
            if o['confidence'] >= .75:
                t['recent'] = (t['recent'] + [o['vectors'][rep].copy()])[-2:]
            t.update(center=o['center'], last_time=frame['time'])
            observations.append({'local_id': o['id'], 'track_id': tid, 'center': o['center'], 'box': o['box'],
                                 'confidence': o['confidence'], 'new_track': fresh,
                                 'displacement_since_observed': displacement if not fresh else None,
                                 'elapsed_since_observed': elapsed if not fresh else None,
                                 'large_displacement_candidate': bool(not fresh and displacement > .2),
                                 'ground_truth_for_evaluation_only': frame['pred_to_gt'].get(o['id'])})
        visible = {o['track_id'] for o in observations}
        states = [{'track_id': tid, 'visible': tid in visible, 'last_observed_center': t['center'],
                   'last_observed_time': t['last_time'], 'current_position': t['center'] if tid in visible else None,
                   'status': 'observed' if tid in visible else 'unobserved_not_proven_occluded'}
                  for tid, t in tracks.items()]
        result.append({'frame': frame['frame'], 'time': frame['time'], 'observations': observations, 'states': states})
    # One global identity assignment for the whole clip, never framewise recoloring.
    gt_ids = sorted({o['id'] for f in frames for o in f['gt']})
    tids = sorted(tracks)
    contingency = np.zeros((len(gt_ids), len(tids)), int)
    switches, opportunities, previous = 0, 0, {}
    for step, (f, r) in enumerate(zip(frames, result)):
        current = {}
        for o in r['observations']:
            gid = o['ground_truth_for_evaluation_only']
            if gid is not None:
                contingency[gt_ids.index(gid), tids.index(o['track_id'])] += 1
                current[gid] = o['track_id']
                if gid in previous:
                    opportunities += 1
                    switches += previous[gid] != o['track_id']
        previous = current
    rr, cc = linear_sum_assignment(-contingency)
    idtp = int(contingency[rr, cc].sum())
    total_gt = sum(len(f['gt']) for f in frames)
    total_pred = sum(len(f['pred']) for f in frames)
    saved_memory = None
    if memory_path is not None:
        memory_path = Path(memory_path)
        memory_path.parent.mkdir(parents=True, exist_ok=True)
        vectors, owners, roles = [], [], []
        for tid, t in tracks.items():
            for role, vector in enumerate([t['anchor']] + t['recent']):
                owners.append(tid)
                roles.append(role)
                vectors.append(vector)
        np.savez_compressed(memory_path, vectors=np.stack(vectors) if vectors else np.zeros((0, 5376)),
                            track_ids=owners, roles=roles)
        saved_memory = {'path': str(memory_path), 'role_definition': '0=initial anchor;1/2=recent reliable observations oldest first',
                        'next_track_id': next_id, 'representation': rep, 'appearance_gate': appearance_gate,
                        'position_gate': position_gate, 'max_age_seconds': max_age,
                        'tracks': [{'track_id': tid, 'last_time': t['last_time'], 'last_center': t['center']}
                                   for tid, t in tracks.items()]}
    return {'method': method, 'representation': rep, 'saved_memory': saved_memory, 'idtp': idtp, 'idfp': total_pred - idtp,
            'idfn': total_gt - idtp, 'gt_instances': total_gt, 'pred_instances': total_pred,
            'idf1': 2 * idtp / (total_gt + total_pred) if total_gt + total_pred else None,
            'switches': int(switches), 'switch_opportunities': opportunities,
            'display_mapping_once_per_video': {tids[c]: gt_ids[r] for r, c in zip(rr, cc) if contingency[r, c] > 0},
            'frames': result}


def aggregate_tracks(results):
    keys = ['idtp', 'idfp', 'idfn', 'gt_instances', 'pred_instances', 'switches', 'switch_opportunities']
    sums = {k: sum(r[k] for r in results) for k in keys}
    d = 2 * sums['idtp'] + sums['idfp'] + sums['idfn']
    sums['idf1'] = 2 * sums['idtp'] / d if d else None
    return sums


def synthetic_checks():
    v = np.eye(2)
    frames = []
    for time, order in enumerate([[0, 1], [1, 0], [] , [1, 0]]):
        ob = [{'id': j + 1, 'vectors': {'raw': v[identity]}, 'center': [.2 + j * .6, .5],
               'box': [.1, .1, .2, .2], 'confidence': 1.} for j, identity in enumerate(order)]
        gt = [{'id': identity + 1} for identity in order]
        frames.append({'time': time, 'frame': time, 'pred': ob, 'gt': gt,
                       'pred_to_gt': {j + 1: identity + 1 for j, identity in enumerate(order)}})
    memory = track(frames, 'raw', 'memory')
    assert memory['idtp'] == 6 and memory['idf1'] == 1
    assert all(s['current_position'] is None for s in memory['frames'][2]['states'])
    assert track(frames, 'raw', 'position')['idf1'] < 1
