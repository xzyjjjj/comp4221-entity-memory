"""Native-pixel instance scoring and established clustering implementations."""
import itertools
import numpy as np
from scipy.ndimage import label, distance_transform_edt
from scipy.optimize import linear_sum_assignment



def cells(mask):
    return mask.reshape(24, 4, 8, 42, 4, 8).sum((2, 5)).transpose(0, 2, 1, 3).reshape(1008, 16)


def grid(array):
    tail = array.shape[2:]
    return array.reshape(24, 42, 4, 4, *tail).transpose(0, 2, 1, 3, *range(4, 4 + len(tail))).reshape(96, 168, *tail)


def filter_small(pred, minimum):
    sizes = np.bincount(pred.ravel())
    keep = np.flatnonzero(sizes >= minimum)
    keep = keep[keep > 0]
    lookup = np.zeros(len(sizes), np.int32)
    lookup[keep] = np.arange(1, len(keep) + 1)
    return lookup[pred]


def connected(mask):
    return label(mask, structure=np.ones((3, 3), np.uint8))[0].astype(np.int32)


def mean_shift(embeddings, mask, bandwidth, seed):
    from sklearn.cluster import MeanShift, get_bin_seeds
    pred = np.zeros(mask.shape, np.int32)
    values = embeddings[mask].astype(np.float32)
    if not len(values):
        return pred
    rng = np.random.default_rng(seed)
    sample = values[rng.choice(len(values), min(1024, len(values)), replace=False)]
    seeds = get_bin_seeds(sample, bandwidth, min_bin_freq=8)
    if len(seeds) > 64:
        seeds = seeds[rng.choice(len(seeds), 64, replace=False)]
    if not len(seeds):
        seeds = sample[:1]
    model = MeanShift(bandwidth=bandwidth, seeds=seeds, cluster_all=True, max_iter=100, n_jobs=1)
    model.fit(sample)
    pred[mask] = model.predict(values).astype(np.int32) + 1
    return pred


def match_stats(pred, gt_counts, valid_counts, ids):
    """pred is an 8px grid; counts retain exact native-pixel GT and ignore areas."""
    assert gt_counts.shape[1:] == pred.shape
    flat = pred.ravel()
    areas = np.bincount(flat, weights=valid_counts.ravel(), minlength=int(flat.max()) + 1)
    active = np.flatnonzero(areas > 0)
    active = active[active > 0]
    intersections = np.stack([np.bincount(flat, weights=g.ravel(), minlength=len(areas))[active]
                              for g in gt_counts]) if len(ids) else np.zeros((0, len(active)))
    gt_areas = gt_counts.sum((1, 2)).astype(np.float64)
    union = gt_areas[:, None] + areas[active][None, :] - intersections
    ious = np.divide(intersections, union, out=np.zeros_like(intersections), where=union > 0)
    display = {}
    matched = []
    if len(ids) and len(active):
        rows, cols = linear_sum_assignment(-ious)
        for r, c in zip(rows, cols):
            if intersections[r, c] > 0:
                display[int(active[c])] = int(ids[r])
            if ious[r, c] > .5:
                matched.append((int(ids[r]), int(active[c]), float(ious[r, c])))
    # Diagnostic thresholds refer to coverage of each true person, not cluster area.
    coverage = np.divide(intersections, gt_areas[:, None], out=np.zeros_like(intersections), where=gt_areas[:, None] > 0)
    substantial = coverage >= .2
    merged, adjacent_merged, adjacent_pairs, pairs = 0, 0, 0, 0
    for i, j in itertools.combinations(range(len(ids)), 2):
        pairs += 1
        is_merged = bool(np.any(substantial[i] & substantial[j]))
        merged += is_merged
        distance = distance_transform_edt(~(gt_counts[i] > 0))
        adjacent = bool(np.any((gt_counts[j] > 0) & (distance <= 2)))
        adjacent_pairs += adjacent
        adjacent_merged += adjacent and is_merged
    split = int((substantial.sum(1) >= 2).sum())
    nmatched = len(matched)
    return {'tp': nmatched, 'fp': len(active) - nmatched, 'fn': len(ids) - nmatched,
            'sum_matched_iou': sum(x[2] for x in matched), 'gt_instances': len(ids), 'pred_instances': len(active),
            'merged_pairs': int(merged), 'gt_pairs': pairs, 'split_people': split,
            'adjacent_merged_pairs': int(adjacent_merged), 'adjacent_pairs': int(adjacent_pairs),
            'matched': matched, 'display_assignment': display}


def aggregate(rows):
    keys = ['tp', 'fp', 'fn', 'sum_matched_iou', 'gt_instances', 'pred_instances',
            'merged_pairs', 'gt_pairs', 'split_people', 'adjacent_merged_pairs', 'adjacent_pairs']
    result = {k: sum(r[k] for r in rows) for k in keys}
    den = result['tp'] + .5 * result['fp'] + .5 * result['fn']
    def div(a, b):
        return a / b if b else None
    result.update(frames=len(rows), pq=div(result['sum_matched_iou'], den),
                  instance_precision=div(result['tp'], result['tp'] + result['fp']),
                  instance_recall=div(result['tp'], result['tp'] + result['fn']),
                  merge_rate=div(result['merged_pairs'], result['gt_pairs']),
                  split_rate=div(result['split_people'], result['gt_instances']),
                  adjacent_merge_rate=div(result['adjacent_merged_pairs'], result['adjacent_pairs']),
                  empty_frames=sum(r['gt_instances'] == 0 for r in rows),
                  false_instances_in_empty=sum(r['pred_instances'] for r in rows if r['gt_instances'] == 0))
    return result


def self_test():
    counts = np.array([[[64, 0, 0]], [[0, 0, 64]]], np.uint8)
    valid = np.full((1, 3), 64)
    perfect = match_stats(np.array([[2, 0, 1]]), counts, valid, [1, 2])
    assert perfect['tp'] == 2 and perfect['fp'] == perfect['fn'] == 0
    assert aggregate([perfect])['pq'] == 1
    merged = match_stats(np.array([[1, 1, 1]]), counts, valid, [1, 2])
    assert merged['merged_pairs'] == 1 and merged['tp'] == 0
    split = match_stats(np.array([[1, 2]]), np.array([[[64, 64]]]), np.full((1, 2), 64), [1])
    assert split['split_people'] == 1 and split['tp'] == 0
    ignored = match_stats(np.array([[1, 2]]), np.array([[[64, 0]]]), np.array([[64, 0]]), [1])
    assert ignored['tp'] == 1 and ignored['fp'] == 0
    assert filter_small(np.array([[1, 1, 2]]), 2).tolist() == [[1, 1, 0]]
