"""One fixed-split instance-embedding experiment; foreground network is frozen."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from instance_utils import cells, grid, connected, mean_shift, filter_small, match_stats, aggregate, self_test

DATA = Path('@ROOT@/data/minimax_people_transfer_20261025')
READOUT = Path('@ROOT@/data/minimax_person_readout_20261026')
OUT = Path('@ROOT@/data/minimax_instance_branch_20261026')
HOME = Path('@ROOT@/src/minimax_instance_branch_20261026')
CHECKPOINT = READOUT / 'runs/standard/raw/best.pt'
BANDWIDTHS = [.5, .75, 1., 1.25, 1.5]
MIN_CELLS = [4, 16, 64]
torch.set_num_threads(4)


def save(name, obj):
    for folder in [OUT, HOME]:
        temporary = folder / (name + '.tmp')
        temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        temporary.replace(folder / name)


def prepare(rows):
    if (OUT / 'targets_ready.json').exists():
        return
    target = np.full((len(rows), 1008, 16), -1, np.int16)
    coverage = []
    (OUT / 'truth').mkdir(exist_ok=True)
    for row in rows:
        i, cid, frame = row['index'], row['clip'], row['frame']
        path = DATA / 'annotations/labels' / cid / f'f{frame:03d}_instance.png'
        instance = np.array(Image.open(path))
        person_path = path.with_name(f'f{frame:03d}_person.png')
        assert hashlib.sha256(person_path.read_bytes()).hexdigest() == row['label_sha256']
        person = np.array(Image.open(person_path))
        assert np.array_equal(instance == 65535, person == 255)
        assert np.array_equal((instance > 0) & (instance < 65535), person == 1)
        ids = sorted(int(v) for v in np.unique(instance) if 0 < v < 65535)
        counts = np.stack([cells(instance == pid) for pid in ids]).astype(np.uint8) if ids else np.zeros((0, 1008, 16), np.uint8)
        valid = cells(instance != 65535).astype(np.uint8)
        ignored = 64 - valid
        selected = np.full((1008, 16), -1, np.int16)
        selected[(counts.sum(0) == 0) & (ignored == 0)] = 0
        for n, pid in enumerate(ids):
            other = counts.sum(0) - counts[n]
            pure = (counts[n] >= 48) & (other <= 3) & (ignored <= 3)
            selected[pure] = pid
            coverage.append({'index': i, 'clip': cid, 'frame': frame, 'id': pid,
                             'native_pixels': int(counts[n].sum()), 'pure_cells': int(pure.sum()),
                             'loss_eligible': int(pure.sum()) >= 8})
        target[i] = selected
        np.savez_compressed(OUT / 'truth' / f'{i:03d}.npz', ids=np.array(ids),
                            counts=np.stack([grid(c) for c in counts]) if ids else np.zeros((0, 96, 168), np.uint8),
                            valid=grid(valid))
    np.save(OUT / 'instance_targets.npy', target)
    save('coverage.json', coverage)
    save('targets_ready.json', {'frames': len(rows), 'label_alignment_verified': True,
                               'instances': len(coverage), 'loss_ineligible_instances': sum(not r['loss_eligible'] for r in coverage)})


def groups_for(frame, target):
    flat = target[frame].reshape(-1)
    return [torch.from_numpy(np.flatnonzero(flat == pid)).cuda() for pid in np.unique(flat)
            if pid > 0 and np.count_nonzero(flat == pid) >= 8]


def discriminative(embedding, groups, sample):
    means, variances = [], []
    for indices in groups:
        if sample and len(indices) > 128:
            indices = indices[torch.randperm(len(indices), device='cuda')[:128]]
        vectors = embedding[indices]
        mean = vectors.mean(0)
        means.append(mean)
        variances.append(F.relu(torch.linalg.vector_norm(vectors - mean, dim=1) - .5).square().mean())
    centers = torch.stack(means)
    variance = torch.stack(variances).mean()
    separation = F.relu(3. - torch.pdist(centers)).square().mean() if len(means) > 1 else variance * 0
    regularization = .001 * torch.linalg.vector_norm(centers, dim=1).mean()
    return variance + separation + regularization, variance, separation


def train(rows, split):
    if (OUT / 'embeddings_ready.json').exists():
        return
    checkpoint = torch.load(CHECKPOINT, weights_only=True, map_location='cuda')
    mean, scale = checkpoint['normalization']['mean'], checkpoint['normalization']['scale']
    assert set(checkpoint['train_clips']) == set(split['train'])
    assert set(checkpoint['validation_clips']) == set(split['validation'])
    fg_model = nn.Sequential(nn.Linear(5376, 32), nn.GELU(), nn.Linear(32, 16)).cuda()
    fg_model.load_state_dict(checkpoint['state'])
    fg_model.eval().requires_grad_(False)
    features = torch.from_numpy(np.load(READOUT / 'features.npy', mmap_mode='r')).cuda()
    target = np.load(OUT / 'instance_targets.npy')
    groups = {i: groups_for(i, target) for i in range(len(rows))}
    frames = {k: [r['index'] for r in rows if r['clip'] in clips] for k, clips in split.items()}
    eligible = {k: [i for i in ids if groups[i]] for k, ids in frames.items()}
    save('loss_frame_counts.json', {k: len(v) for k, v in eligible.items()})
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    head = nn.Sequential(nn.Linear(5376, 32), nn.GELU(), nn.Linear(32, 128)).cuda()
    assert sum(p.numel() for p in head.parameters()) == 176288
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.0001)
    best, stale, history = float('inf'), 0, []
    began = time.monotonic()
    for epoch in range(1, 61):
        head.train()
        order = np.array(eligible['train'])[np.random.default_rng(42 + epoch).permutation(len(eligible['train']))]
        totals = []
        for start in range(0, len(order), 4):
            batch = order[start:start + 4].tolist()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                embedding = head((features[batch] - mean) / scale).float().reshape(len(batch), -1, 8)
            losses = [discriminative(embedding[j], groups[i], True)[0] for j, i in enumerate(batch)]
            loss = torch.stack(losses).mean()
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            totals.append(float(loss.detach()))
        head.eval()
        val_losses = []
        with torch.no_grad():
            for i in eligible['validation']:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    embedding = head((features[i] - mean) / scale).float().reshape(-1, 8)
                val_losses.append(float(discriminative(embedding, groups[i], False)[0]))
        validation = float(np.mean(val_losses))
        if validation < best:
            best, stale = validation, 0
            torch.save({'state': {k: v.cpu() for k, v in head.state_dict().items()}, 'epoch': epoch,
                        'mean': mean.cpu(), 'scale': scale.cpu(), 'validation_loss': validation,
                        'embedding_dimensions': 8, 'split': split}, OUT / 'best.pt')
        else:
            stale += 1
        status = {'epoch': epoch, 'train_loss': float(np.mean(totals)), 'validation_loss': validation,
                  'best_validation_loss': best, 'seconds': time.monotonic() - began,
                  'peak_gpu_gib': torch.cuda.max_memory_allocated() / 2**30}
        history.append(status)
        save('history.json', history)
        print('EPOCH', json.dumps(status), flush=True)
        if stale >= 8:
            break
    best_checkpoint = torch.load(OUT / 'best.pt', weights_only=True, map_location='cuda')
    head.load_state_dict(best_checkpoint['state'])
    head.eval()
    (OUT / 'embeddings').mkdir(exist_ok=True)
    old_test = np.load(READOUT / 'runs/standard/raw/test_probabilities.npz')
    old_predictions = {int(i): p for i, p in zip(old_test['frame_indices'], old_test['probabilities'])}
    with torch.no_grad():
        for i in frames['validation'] + frames['test']:
            x = (features[i] - mean) / scale
            with torch.autocast('cuda', dtype=torch.bfloat16):
                embeddings = head(x).float().reshape(1008, 16, 8)
                foreground = fg_model(x).float().sigmoid()
            fg = foreground.cpu().numpy()
            if i in old_predictions:
                np.testing.assert_array_equal(fg >= .5, old_predictions[i] >= .5)
            np.savez_compressed(OUT / 'embeddings' / f'{i:03d}.npz', embedding=grid(embeddings.cpu().numpy()), foreground=grid(fg))
    save('embeddings_ready.json', {'best_epoch': best_checkpoint['epoch'], 'frames': len(frames['validation']) + len(frames['test']),
                                  'frozen_foreground_prediction_parity': True, 'seconds': time.monotonic() - began})


def load_frame(index):
    with np.load(OUT / 'truth' / f'{index:03d}.npz') as a:
        truth = {k: a[k] for k in a.files}
    with np.load(OUT / 'embeddings' / f'{index:03d}.npz') as a:
        features = {k: a[k] for k in a.files}
    return truth, features


def tune(rows, split):
    if (OUT / 'selection.json').exists():
        return json.loads((OUT / 'selection.json').read_text())
    trials = {('connected', None, size): [] for size in MIN_CELLS}
    trials.update({('embedding', bw, size): [] for bw in BANDWIDTHS for size in MIN_CELLS})
    selected_rows = [r for r in rows if r['clip'] in split['validation']]
    for n, row in enumerate(selected_rows):
        truth, data = load_frame(row['index'])
        mask = data['foreground'] >= .5
        segmentations = [('connected', None, connected(mask))]
        for bw in BANDWIDTHS:
            segmentations.append(('embedding', bw, mean_shift(data['embedding'], mask, bw, 20261026 + row['index'])))
        for method, bw, labels in segmentations:
            for size in MIN_CELLS:
                trials[method, bw, size].append(match_stats(filter_small(labels, size), truth['counts'], truth['valid'], truth['ids']))
        print('VALIDATION CLUSTER', n + 1, '/', len(selected_rows), flush=True)
    table = [{'method': method, 'bandwidth': bw, 'min_cells': size, **aggregate(values)}
             for (method, bw, size), values in trials.items()]
    chosen = {}
    for method in ['connected', 'embedding']:
        options = [t for t in table if t['method'] == method]
        best = max(options, key=lambda t: t['pq'])
        chosen[method] = {k: best[k] for k in ['bandwidth', 'min_cells', 'pq']}
    save('validation_grid.json', table)
    save('selection.json', {'chosen': chosen, 'criterion': 'maximum pooled instance PQ on validation only, first grid entry breaks ties',
                            'validation_clips': split['validation'], 'test_not_used': True})
    return json.loads((OUT / 'selection.json').read_text())


def evaluate(rows, split, selection):
    records = []
    (OUT / 'predictions').mkdir(exist_ok=True)
    for row in [r for r in rows if r['clip'] in split['test']]:
        truth, data = load_frame(row['index'])
        labels = {}
        for scope, mask in [('end_to_end', data['foreground'] >= .5), ('annotated_foreground', truth['counts'].sum(0) >= 32)]:
            for method in ['connected', 'embedding']:
                config = selection['chosen'][method]
                pred = connected(mask) if method == 'connected' else mean_shift(data['embedding'], mask, config['bandwidth'], 20261026 + row['index'])
                pred = filter_small(pred, config['min_cells'])
                labels[scope + '_' + method] = pred.astype(np.uint16)
                stats = match_stats(pred, truth['counts'], truth['valid'], truth['ids'])
                records.append({**row, 'scope': scope, 'method': method, **stats})
        np.savez_compressed(OUT / 'predictions' / f'{row["index"]:03d}.npz', **labels)
        print('TESTED', row['clip'], row['frame'], flush=True)
    summaries = []
    for scope in ['end_to_end', 'annotated_foreground']:
        for method in ['connected', 'embedding']:
            for scene in ['all', 'table', 'sameblue', 'park', 'occlusion', 'empty']:
                rr = [r for r in records if r['scope'] == scope and r['method'] == method and (scene == 'all' or r['scene'] == scene)]
                summaries.append({'scope': scope, 'method': method, 'scene': scene,
                                  'videos': len({r['clip'] for r in rr}), **aggregate(rr)})
    save('metrics.json', {'summary': summaries, 'frames': records})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', default='9')
    args = parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == args.gpu
    OUT.mkdir(exist_ok=True)
    rows = json.loads((READOUT / 'frames.json').read_text())
    split = json.loads((READOUT / 'splits.json').read_text())['standard']
    fingerprint = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    if not (OUT / 'protocol.json').exists():
        save('protocol.json', {'status': 'fixed_before_training_and_test', 'task': 'single-frame visible-person instance segmentation',
            'split': split, 'foreground_checkpoint': str(CHECKPOINT), 'foreground_checkpoint_sha256': fingerprint,
            'foreground': 'frozen raw 5376->32->16 head, original threshold0.5 and original train-only normalization',
            'instance_head': 'independent 5376->32 GELU->128, reshaped to 16 subcells x 8 embedding dimensions; 176288 parameters',
            'loss': 'per-frame discriminative loss: per-person mean squared hinge distance outside radius0.5; mean squared hinge pair-center distance below3.0; 0.001 mean center norm',
            'loss_sampling': 'up to128 random pure subcells per person per training step; all eligible subcells in validation; equal person weight within frame and equal frame weight',
            'purity': '>=48/64 pixels from one person; other-person and ignore pixels each <=3/64; minimum8 pure cells per person for loss only; evaluation retains all labeled instances',
            'training': 'AdamW lr0.001 weight_decay0.0001, maximum60 epochs, patience8, seed42, batches4 frames; validation embedding loss selects checkpoint',
            'clustering': 'sklearn MeanShift, no known person count; <=1024 randomly sampled foreground cells, bin seeds minfreq8 capped64; max_iter100; predict all foreground cells',
            'bandwidth_candidates': BANDWIDTHS, 'minimum_cluster_cells_candidates': MIN_CELLS,
            'baseline': '8-connected components of identical frozen foreground; its minimum size selected independently on validation',
            'selection': 'pooled validation PQ only; same selected parameters reused for annotated-foreground diagnostic',
            'scoring': 'native-pixel intersections excluding ignore; Hungarian match IoU>0.5; pooled PQ=sum matched IoU/(TP+0.5FP+0.5FN), including empty-frame FP',
            'merge': 'a true-person pair is merged if one predicted cluster covers >=20% of EACH true person; denominator all true pairs per frame',
            'split_error': 'a true person is split if >=2 predicted clusters each cover >=20% of its native visible area; denominator frame-person instances',
            'adjacency': 'GT masks have occupied 8px cells within Euclidean distance2 cells; approximate <=16px criterion',
            'annotated_foreground': 'diagnostic only; each8px cell has >=32 actual person pixels; uses GT foreground but never GT IDs for clustering',
            'limitations': 'same existing video split, one seed, old foreground chosen from prior experiment; not a new blind benchmark or cross-video identity system; new generated videos excluded'})
    protocol = json.loads((OUT / 'protocol.json').read_text())
    if isinstance(protocol['split'], str):
        protocol['split_error'] = protocol['split']
        protocol['split'] = split
        protocol['metadata_correction'] = 'Restored split lists from the unchanged source split file after fixing duplicate JSON key; no training or clustering choices changed.'
        save('protocol.json', protocol)
    self_test()
    prepare(rows)
    train(rows, split)
    torch.cuda.empty_cache()
    selection = tune(rows, split)
    evaluate(rows, split, selection)
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() == fingerprint
    save('validation.json', {'metric_synthetic_cases': True, 'frozen_checkpoint_hash_unchanged': True,
                            'train_validation_test_disjoint': all(not (set(split[a]) & set(split[b])) for a, b in [('train','test'),('train','validation'),('test','validation')]),
                            'cluster_selection_validation_only': True, 'known_person_count_used_for_clustering': False})
    from report_instance import report
    report()
    save('complete.json', {'status': 'complete', 'split': 'standard', 'test_videos': len(split['test']), 'gpu': args.gpu})
    print('EXPERIMENT COMPLETE', flush=True)


if __name__ == '__main__':
    main()
