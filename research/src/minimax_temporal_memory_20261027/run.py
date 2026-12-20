"""Frozen cross-frame readout, explicit memory, and a separate car case study."""
import hashlib
import json
import os
import time

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn

from common import *

torch.set_num_threads(4)
FG = READOUT / 'runs/standard/raw/best.pt'
EMB = INSTANCE / 'best.pt'


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compact(frame):
    return {k: v for k, v in frame.items() if k not in ['gt', 'pred']} | {
        scope: [{k: v for k, v in o.items() if k != 'vectors'} for o in frame[scope]] for scope in ['gt', 'pred']}


def create_frame(key, raw, embedding, prob, pred, image, gt, mean, scale, metadata):
    ids = [int(p) for p in np.unique(gt) if 0 < p < 65535] if gt is not None else []
    valid = grid(cells(gt != 65535)) if gt is not None else np.full((96, 168), 64)
    counts = np.stack([grid(cells(gt == p)) for p in ids]) if ids else np.zeros((0, 96, 168), np.uint16)
    gtobj = objects(raw, embedding, prob, list(zip(ids, counts)), image, mean, scale)
    predobj = objects(raw, embedding, prob, [(int(p), (pred == p).astype(float) * 64)
                                           for p in np.unique(pred) if p > 0], image, mean, scale)
    stats = match_stats(pred, counts, valid, ids)
    p2g = {pid: gid for gid, pid, _ in stats['matched']}
    record = dict(key=key, gt=gtobj, pred=predobj, pred_to_gt=p2g, segmentation=stats, **metadata)
    np.savez_compressed(OUT / 'frames' / f'{key}.npz', pred=pred, embedding=embedding,
                        probability=prob, gt_counts=counts, gt_ids=ids, valid=valid)
    save('frames/' + key + '.json', compact(record))
    return record


def prepare_base(rows, split, norm, features):
    selections = json.loads((INSTANCE / 'selection.json').read_text())['chosen']['embedding']
    clips = {}
    for row in rows:
        if row['clip'] not in split['validation'] + split['test']:
            continue
        i, cid, f = row['index'], row['clip'], row['frame']
        image_path = DATA / 'clips' / cid / 'frames' / f'f{f:03d}.png'
        gt_path = DATA / 'annotations/labels' / cid / f'f{f:03d}_instance.png'
        assert fingerprint(image_path) == row['source_sha256']
        arrays = np.load(INSTANCE / 'embeddings' / f'{i:03d}.npz')
        e, prob = arrays['embedding'], arrays['foreground']
        if cid in split['test']:
            pred = np.load(INSTANCE / 'predictions' / f'{i:03d}.npz')['end_to_end_embedding']
        else:
            pred = filter_small(mean_shift(e, prob >= .5, selections['bandwidth'], 20261026 + i), selections['min_cells'])
        key = f'base_{i:03d}'
        frame = create_frame(key, features[i], e, prob, pred,
                             np.array(Image.open(image_path).convert('RGB')), np.array(Image.open(gt_path)),
                             *norm, metadata={'clip': cid, 'scene': row['scene'], 'frame': f,
                                              'time': f / 24, 'index': i, 'source': str(image_path),
                                              'gt_path': str(gt_path), 'gt_sha256': fingerprint(gt_path),
                                              'time_index': row['time_index'], 'has_gt': True})
        clips.setdefault(cid, []).append(frame)
    for cid in clips:
        clips[cid].sort(key=lambda x: x['frame'])
    return clips


def propagation(frames, get_raw, norm, rep, mode, prefix):
    mean, scale = norm
    initial = np.load(OUT / 'frames' / (frames[0]['key'] + '.npz'))
    counts = initial['gt_counts']
    if not len(counts):
        return None
    ids = initial['gt_ids'].astype(int)
    area32 = counts.reshape(len(ids), 24, 4, 42, 4).sum((2, 4)).reshape(len(ids), -1)
    maximum = area32.max(0)
    labels = np.where(maximum >= 512, ids[area32.argmax(0)], 0)
    valid32 = initial['valid'].reshape(24, 4, 42, 4).sum((1, 3)).reshape(-1) >= 972
    def xfeature(frame):
        x = get_raw(frame).copy()
        if rep == 'frame_centered':
            x -= x.mean(0)
        elif rep == 'standardized':
            x = (x - mean) / scale
        return torch.nn.functional.normalize(torch.as_tensor(x, device='cuda'), dim=1)
    anchor_x = xfeature(frames[0])[torch.as_tensor(valid32, device='cuda')]
    anchor_y = torch.as_tensor(labels[valid32], device='cuda', dtype=torch.long)
    queue = []
    rows = []
    for f in frames[1:]:
        x = xfeature(f)
        memory = [(anchor_x, anchor_y)] + (queue[-2:] if mode == 'queue' else [])
        mx = torch.cat([v[0] for v in memory])
        my = torch.cat([v[1] for v in memory])
        sim = x @ mx.T
        _, nearest = sim.topk(min(5, len(my)), dim=1)
        candidates = my[nearest]
        votes = torch.nn.functional.one_hot(candidates, num_classes=int(ids.max()) + 1).float().mean(1)
        confidence, predicted = votes.max(1)
        confident = confidence >= .8
        if mode == 'queue':
            queue = (queue + [(x[confident], predicted[confident])])[-2:]
        labels = predicted.cpu().numpy().reshape(24, 42).repeat(4, 0).repeat(4, 1)
        np.save(OUT / 'propagation' / f'{prefix}_{mode}_{f["key"]}.npy', labels.astype(np.uint16))
        gt = np.load(OUT / 'frames' / (f['key'] + '.npz'))
        scores = []
        for pid in ids:
            indices = np.where(gt['gt_ids'] == pid)[0]
            true = gt['gt_counts'][indices[0]] if len(indices) else np.zeros((96, 168))
            pred = labels == pid
            intersection = float(true[pred].sum())
            union = float(true.sum() + gt['valid'][pred].sum() - intersection)
            scores.append({'id': int(pid), 'visible_gt': bool(true.sum()),
                           'iou': intersection / union if union else None,
                           'pred_area': int(gt['valid'][pred].sum()), 'gt_area': int(true.sum())})
        rows.append({'frame': f['frame'], 'key': f['key'], 'has_gt': f['has_gt'], 'instances': scores})
    visible = [s['iou'] for r in rows if r['has_gt'] for s in r['instances'] if s['visible_gt']]
    absent = [s['pred_area'] for r in rows if r['has_gt'] for s in r['instances'] if not s['visible_gt']]
    return {'clip': frames[0]['clip'], 'mode': mode, 'representation': rep,
            'anchor_ids': ids.tolist(), 'visible_queries': len(visible),
            'mean_visible_iou': float(np.mean(visible)) if visible else None,
            'absent_queries': len(absent), 'absent_pred_pixels': int(sum(absent)), 'frames': rows}


def prepare_car(norm):
    fgcp = torch.load(FG, weights_only=True, map_location='cuda')
    ecp = torch.load(EMB, weights_only=True, map_location='cuda')
    fg = nn.Sequential(nn.Linear(5376, 32), nn.GELU(), nn.Linear(32, 16)).cuda().eval()
    emb = nn.Sequential(nn.Linear(5376, 32), nn.GELU(), nn.Linear(32, 128)).cuda().eval()
    fg.load_state_dict(fgcp['state'])
    emb.load_state_dict(ecp['state'])
    mean = fgcp['normalization']['mean']
    scale = fgcp['normalization']['scale']
    source = CAR / 'position_probe_20261018'
    captures, frames = {}, []
    annotated = {1: [0, 48, 96, 191], 2: [0, 60, 110, 191]}
    provenance = []
    for segment in [1, 2]:
        path = source / f'segment{segment}/layer24_step48.generated.pt'
        cap = torch.load(str(path), weights_only=True, mmap=True)
        captures[segment] = cap
        starts = cap['mapping']['nominal_frame_starts'].numpy()
        widths = cap['mapping']['nominal_frame_widths'].numpy()
        video = source / f'segment{segment}/video.mp4'
        reader = cv2.VideoCapture(str(video))
        decoded = []
        while True:
            ok, im = reader.read()
            if not ok:
                break
            decoded.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        reader.release()
        assert len(decoded) == 192
        provenance.append({'segment': segment, 'video': str(video), 'video_sha256': fingerprint(video),
                           'feature': str(path), 'size_bytes': path.stat().st_size,
                           'mapping': 'nominal spans, not exact receptive fields'})
        samples = sorted(set((starts + (widths - 1) // 2).tolist() + annotated[segment]))
        for f in samples:
            ix = np.flatnonzero((starts <= f) & (f < starts + widths))
            assert len(ix) == 1
            raw = cap['hidden'][int(ix[0])].float().reshape(-1, 5376).numpy()
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                x = (torch.as_tensor(raw, device='cuda') - mean) / scale
                probability = fg(x).float().sigmoid().cpu().numpy()
                embedding = emb(x).float().reshape(1008, 16, 8).cpu().numpy()
            prob, e = grid(probability), grid(embedding)
            pred = filter_small(mean_shift(e, prob >= .5, 1., 20261027 + segment * 1000 + f), 64)
            key = f'car_s{segment}_f{f:03d}'
            image_path = OUT / 'images' / (key + '.png')
            Image.fromarray(decoded[f]).save(image_path)
            gt_path = CAR / 'mask_review/masks' / f's{segment}_f{f:03d}_instances.png'
            has_gt = f in annotated[segment]
            if has_gt:
                ref = np.array(Image.open(CAR / 'mask_review/frames' / f's{segment}_f{f:03d}.png'))
                np.testing.assert_array_equal(decoded[f], ref)
            frame = create_frame(key, raw, e, prob, pred, decoded[f],
                                 np.array(Image.open(gt_path)) if has_gt else None, *norm,
                                 metadata={'clip': 'car_two_segments', 'scene': 'car', 'frame': (segment - 1) * 192 + f,
                                           'local_frame': f, 'segment': segment, 'time': (segment - 1) * 8 + f / 24,
                                           'source': str(image_path), 'time_index': int(ix[0]), 'has_gt': has_gt,
                                           'gt_path': str(gt_path) if has_gt else None})
            frames.append(frame)
        print('CAR PREPARED', segment, len(frames), flush=True)
    save('car_provenance.json', provenance)
    return frames, captures


def main():
    assert len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) == 1 and os.environ.get("CUDA_VISIBLE_DEVICES")
    for folder in ['frames', 'propagation', 'images']:
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    (HOME / 'figures').mkdir(exist_ok=True)
    if not (HOME / 'data').exists():
        (HOME / 'data').symlink_to(OUT, target_is_directory=True)
    synthetic_checks()
    checkpoints = {str(p): fingerprint(p) for p in [FG, EMB]}
    split = json.loads((READOUT / 'splits.json').read_text())['standard']
    save('protocol.json', {'date': '2026-10-27', 'training': False, 'checkpoints': checkpoints, 'split': split,
         'selection': 'validation only; highest mean adjacent/first-last GT retrieval accuracy among raw/frame_centered/standardized; ties prefer first; tracking gates selected on validation pooled global IDF1',
         'representations': REPS, 'pooling': 'all visible native pixels area weighted over 32px raw tokens / 8px embedding cells; mixed boundary tokens retained; >=128px per object',
         'retrieval': 'source ID present in target, >=2 eligible annotated target people; nearest neighbor with ties fractionally credited; no bijection constraint; prediction scope includes unmatched candidates',
         'predicted_queries': 'same GT query denominator; source and target predictions must match GT IoU>0.5; all other cases counted as failures in end-to-end score; conditional score separately excludes them',
         'tracking': 'fixed masks; Hungarian gated matching; position baseline versus anchor appearance versus anchor+last2 reliable descriptors; confidence>=.75 for updates; five-second activity window',
         'gate_candidates': {'appearance': [.2, .4, .6], 'position': [.1, .25, .5]},
         'identity_score': 'match masks per frame IoU>0.5 then one global GT-track assignment per video; IDF1 over sampled frame instances, no interpolated frames',
         'propagation': 'VDM-inspired baseline, not exact paper reproduction: GT first-frame majority32px labels; top5 cosine vote including background; optional anchor+last2 propagated frames; .8 vote confidence for queue updates; no target GT or predicted masks used',
         'car': 'separate previously inspected 2-generation case, 8 draft-labeled frames; all nominal feature time spans rendered; persistent memory max_age20s; no generation intervention',
         'limits': ['five sampled frames per standard video', 'full-video context in activations, not causal backbone',
                    'fixed late step48/block24 only', 'no fresh identity training', 'car labels remain draft pending user audit',
                    'expansion60 videos not used for model selection or training']})
    ck = torch.load(FG, weights_only=True, map_location='cpu')
    norm = (ck['normalization']['mean'].numpy(), ck['normalization']['scale'].numpy())
    features = np.load(READOUT / 'features.npy', mmap_mode='r')
    rows = json.loads((READOUT / 'frames.json').read_text())
    clips = prepare_base(rows, split, norm, features)
    save('progress.json', {'stage': 'base_features_ready', 'clips': len(clips)})
    matches = []
    for cid, fs in clips.items():
        for scope in ['gt', 'pred']:
            matches += retrieval(fs, scope, cid, fs[0]['scene'])
    validation = [r for r in matches if r['clip'] in split['validation']]
    test = [r for r in matches if r['clip'] in split['test']]
    scores = {}
    for rep in ['raw', 'frame_centered', 'standardized']:
        rr = [r for r in validation if r['scope'] == 'gt' and r['representation'] == rep and r['usable']]
        scores[rep] = float(np.mean([r['credit'] for r in rr]))
    rep = max(scores, key=scores.get)
    trials = []
    settings = {}
    for method in ['position', 'anchor', 'memory']:
        for gate in ([.1, .25, .5] if method == 'position' else [.2, .4, .6]):
            rr = [track(clips[c], rep, method, appearance_gate=gate, position_gate=gate) for c in split['validation']]
            trials.append({'method': method, 'gate': gate, **aggregate_tracks(rr)})
        settings[method] = max([t for t in trials if t['method'] == method], key=lambda t: t['idf1'])['gate']
    save('selection.json', {'representation': rep, 'validation_retrieval_scores': scores,
                             'tracking_gates': settings, 'validation_tracking_grid': trials})
    save('retrieval.json', {'validation': summarize_retrieval(validation), 'test': summarize_retrieval(test), 'records': matches})
    print('SELECTED', rep, settings, flush=True)
    tracks, prop = [], []
    for cid in split['test']:
        fs = clips[cid]
        for method in ['position', 'anchor', 'memory']:
            r = track(fs, rep, method, appearance_gate=settings[method], position_gate=settings[method])
            r.update(clip=cid, scene=fs[0]['scene'])
            tracks.append(r)
            save('tracks/' + cid + '_' + method + '.json', r)
        for mode in ['anchor', 'queue']:
            result = propagation(fs, lambda f: features[f['index']], norm, rep, mode, cid)
            if result:
                prop.append(result)
        print('TEST COMPLETE', cid, flush=True)
    save('tracking.json', {'summary': [{'method': m, **aggregate_tracks([r for r in tracks if r['method'] == m])}
                                       for m in ['position', 'anchor', 'memory']], 'clips': tracks})
    save('propagation.json', prop)
    save('progress.json', {'stage': 'standard_complete', 'test_videos': len(split['test'])})
    if os.environ.get("STANDARD_ONLY") == "1":
        return
    car, captures = prepare_car(norm)
    car_sparse = [f for f in car if f['has_gt']]
    car_match = []
    for scope in ['gt', 'pred']:
        car_match += retrieval(car_sparse, scope, 'car_two_segments', 'car')
    car_tracks = []
    for method in ['position', 'anchor', 'memory']:
        dense = track(car, rep, method, appearance_gate=settings[method], position_gate=settings[method], max_age=20.)
        # Dense rows without labels must never enter the quantitative identity denominator.
        dense['quantitative_metrics_valid'] = False
        for k in ['idtp', 'idfp', 'idfn', 'idf1', 'gt_instances', 'pred_instances', 'switches', 'switch_opportunities']:
            dense.pop(k)
        dense['clip'] = 'car_two_segments'
        car_tracks.append(dense)
        save('tracks/car_' + method + '.json', dense)
    car_prop = []
    for mode in ['anchor', 'queue']:
        car_prop.append(propagation(car, lambda f: captures[f['segment']]['hidden'][f['time_index']].float().reshape(-1, 5376).numpy(),
                                    norm, rep, mode, 'car'))
    save('car_results.json', {'retrieval': summarize_retrieval(car_match), 'matches': car_match,
                             'propagation': car_prop, 'tracks': car_tracks,
                             'sparse_frames': [compact(f) for f in car_sparse],
                             'all_frames': [compact(f) for f in car]})
    assert checkpoints == {str(p): fingerprint(p) for p in [FG, EMB]}
    save('validation.json', {'synthetic_swap_and_occlusion_tracking': True, 'checkpoints_unchanged': True,
                            'training_performed': False, 'car_decoded_frames_equal_annotation_sources': True,
                            'standard_test_clips': len(split['test']), 'car_nominal_samples': len(car),
                            'test_gt_not_used_in_tracker': True, 'propagation_gt_used_only_for_initialization': True})
    from report import report
    report()
    save('complete.json', {'status': 'complete', 'time': time.strftime('%Y-%m-%d %H:%M:%S')})
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    main()
