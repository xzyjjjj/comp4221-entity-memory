"""Prepare frozen token features, native-pixel count targets and video-level splits."""
from pathlib import Path
import hashlib
import json
import os

import numpy as np
from PIL import Image
import torch

DATA = Path('@ROOT@/data/minimax_people_transfer_20261025')
OUT = Path('@ROOT@/data/minimax_person_readout_20261026')
SCENES = ['park', 'table', 'occlusion', 'sameblue', 'empty']
torch.set_num_threads(4)


def save(name, data):
    temporary = OUT / (name + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(OUT / name)


def counts8(mask):
    return mask.reshape(24, 4, 8, 42, 4, 8).sum((2, 5)).transpose(0, 2, 1, 3).reshape(1008, 16)


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / 'logs').mkdir(exist_ok=True)
    manifest_path = DATA / 'annotations/manifest.json'
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if (OUT / 'cache_ready.json').exists():
        assert json.loads((OUT / 'cache_ready.json').read_text())['annotation_manifest_sha256'] == manifest_hash
        print('CACHE ALREADY READY', flush=True)
        return
    manifest = json.loads(manifest_path.read_text())
    records = {(r['clip'], r['frame']): r for r in manifest['frames']}
    selected = {r['clip'] for r in manifest['frames']}
    clips = [c for c in json.loads((DATA / 'protocol.json').read_text())['clips'] if c['id'] in selected]
    assert len(clips) == 118 and len(records) == 590
    split = {'train': [], 'validation': [], 'test': []}
    rng = np.random.default_rng(20261026)
    for scene in SCENES:
        ids = sorted(c['id'] for c in clips if c['scene'] == scene)
        rng.shuffle(ids)
        split['test'] += ids[:4]
        split['validation'] += ids[4:8]
        split['train'] += ids[8:]
    assert not (set(split['train']) & set(split['test']) or set(split['train']) & set(split['validation']) or set(split['test']) & set(split['validation']))
    folds = {'standard': split}
    scene_of = {c['id']: c['scene'] for c in clips}
    for scene in SCENES[:-1]:
        folds['leave_' + scene] = {
            'train': [cid for cid in split['train'] if scene_of[cid] != scene],
            'validation': [cid for cid in split['validation'] if scene_of[cid] != scene],
            'test': sorted(cid for cid in selected if scene_of[cid] == scene) + [cid for cid in split['test'] if scene_of[cid] == 'empty']}
    for fold in folds.values():
        assert all(not (set(fold[a]) & set(fold[b])) for a, b in [('train', 'test'), ('train', 'validation'), ('validation', 'test')])
    save('splits.json', folds)
    save('protocol.json', {'task': 'visible real-person binary segmentation from frozen activation; no identity or 128-dimensional model',
        'feature': 'DiT block24, zero-based step48, 5376 dimensions; nominal frame mapping',
        'representations': ['raw', 'frame_centered'], 'head': '5376 -> Linear32 -> GELU -> Linear16; 4x4 spatial subcells per 32px token',
        'output': '96x168 person-probability grid, nearest upsampled to 768x1344; no ground-truth region given as input',
        'labels': 'foreground 1, background 0, ignore 255; visible bodies only, all clothing and instance IDs included',
        'targets': 'native 8x8-cell foreground and valid-pixel counts; fractional BCE targets, ignore weighted out',
        'normalization': 'per-channel mean and std fit only on training videos, separately per fold and input mode; frame centering precedes normalization',
        'loss': 'BCEWithLogits, train-only negative/positive pixel ratio as pos_weight, valid-pixel weights',
        'selection': 'minimum validation weighted BCE; fixed probability threshold 0.5; no test tuning',
        'epochs': 40, 'early_stopping_patience': 6, 'batch_tokens': 2048, 'seed': 42,
        'optimizer': 'AdamW lr=0.001, weight_decay=0.0001', 'split_seed': 20261026,
        'standard_videos': {k: len(v) for k, v in split.items()}, 'folds': list(folds),
        'evaluation': 'native-pixel TP/FP/FN/TN computed exactly from per-subcell counts; first aggregate frames within video then equally average videos; foreground IoU only videos with foreground, empty FP area on videos with no foreground',
        'external_test': 'expansion_20261026, not read by training or model selection',
        'limitations': 'existing videos were previously inspected in diagnostic experiments; standard test is not a fully blind new-data benchmark; fixed layer and diffusion step',
        'annotation_manifest_sha256': manifest_hash})
    features = np.lib.format.open_memmap(OUT / 'features.npy', mode='w+', dtype=np.float32, shape=(590, 1008, 5376))
    fg = np.zeros((590, 1008, 16), np.uint8)
    valid = np.zeros_like(fg)
    rows, sources = [], []
    index = 0
    for clip in clips:
        cid = clip['id']
        feature_path = DATA / 'clips' / cid / 'layer24_step48.generated.pt'
        data = torch.load(str(feature_path), weights_only=True, mmap=True)
        starts = data['mapping']['nominal_frame_starts']
        widths = data['mapping']['nominal_frame_widths']
        for frame in clip['selected_frames']:
            rec = records[cid, frame]
            source = DATA / 'clips' / cid / 'frames' / f'f{frame:03d}.png'
            assert hashlib.sha256(source.read_bytes()).hexdigest() == rec['source_sha256']
            label_path = DATA / 'annotations/labels' / cid / f'f{frame:03d}_person.png'
            label = np.array(Image.open(label_path))
            assert label.shape == (768, 1344) and set(np.unique(label)).issubset({0, 1, 255})
            ix = torch.where((starts <= frame) & (frame < starts + widths))[0]
            assert len(ix) == 1
            activation = data['hidden'][int(ix)].float().reshape(1008, 5376)
            assert torch.isfinite(activation).all()
            features[index] = activation.numpy()
            fg[index] = counts8(label == 1)
            valid[index] = counts8(label != 255)
            assert int(fg[index].sum()) == int((label == 1).sum())
            assert int(valid[index].sum()) == int((label != 255).sum())
            assert (fg[index] <= valid[index]).all()
            # Independently verify subcell ordering against direct native-pixel scoring.
            if index == 0:
                pred = np.random.default_rng(42).integers(0, 2, (1008, 16)).astype(bool)
                pixel = pred.reshape(24, 42, 4, 4).transpose(0, 2, 1, 3).reshape(96, 168).repeat(8, 0).repeat(8, 1)
                assert int((fg[index] * pred).sum()) == int(((label == 1) & pixel).sum())
                assert int(((valid[index] - fg[index]) * pred).sum()) == int(((label == 0) & pixel).sum())
            rows.append({'index': index, 'clip': cid, 'scene': clip['scene'], 'frame': frame,
                         'time_index': int(ix), 'source_sha256': rec['source_sha256'],
                         'label_sha256': hashlib.sha256(label_path.read_bytes()).hexdigest()})
            index += 1
        st = feature_path.stat()
        sources.append({'clip': cid, 'path': str(feature_path), 'size': st.st_size, 'mtime_ns': st.st_mtime_ns})
        del data
        print('PREPARED', cid, index, '/590', flush=True)
    assert index == 590
    features.flush()
    del features
    np.savez(OUT / 'targets.npz', foreground=fg, valid=valid)
    save('frames.json', rows)
    save('feature_sources.json', sources)
    save('cache_ready.json', {'frames': index, 'clips': len(clips), 'shape': [590, 1008, 5376],
         'annotation_manifest_sha256': manifest_hash, 'label_count_alignment': True, 'native_pixel_count_parity': True,
         'split_videos_disjoint': True, 'pid': os.getpid()})
    print('CACHE COMPLETE', flush=True)


if __name__ == '__main__':
    main()
