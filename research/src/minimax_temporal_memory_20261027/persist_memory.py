"""Persist the actual appearance memory, verifying replay against prior trajectories."""
import json
import numpy as np
from PIL import Image
import torch
from common import *

torch.set_num_threads(4)
selection = json.loads((HOME / 'selection.json').read_text())
cp = torch.load(READOUT / 'runs/standard/raw/best.pt', weights_only=True, map_location='cpu')
norm = cp['normalization']['mean'].numpy(), cp['normalization']['scale'].numpy()
cache = np.load(READOUT / 'features.npy', mmap_mode='r')
captures = {}


def reconstruct(meta):
    if meta['key'].startswith('base_'):
        raw = cache[meta['index']]
    else:
        if meta['key'].startswith('car_'):
            path = CAR / f'position_probe_20261018/segment{meta["segment"]}/layer24_step48.generated.pt'
        else:
            path = DATA / 'expansion_20261026/clips' / meta['clip'] / 'layer24_step48.generated.pt'
        if str(path) not in captures:
            captures[str(path)] = torch.load(str(path), weights_only=True, mmap=True)
        raw = captures[str(path)]['hidden'][meta['time_index']].float().reshape(-1, 5376).numpy()
    arrays = np.load(OUT / 'frames' / (meta['key'] + '.npz'))
    meta = dict(meta)
    meta['pred'] = objects(raw, arrays['embedding'], arrays['probability'],
                           [(int(p), (arrays['pred'] == p) * 64.) for p in np.unique(arrays['pred']) if p > 0],
                           np.array(Image.open(meta['source']).convert('RGB')), *norm)
    meta['pred_to_gt'] = {int(k): int(v) for k, v in meta['pred_to_gt'].items()}
    return meta


rows = []
for path in sorted((HOME / 'tracks').glob('*_memory.json')):
    if path.name == 'car_memory.json':
        meta = json.loads((HOME / 'car_results.json').read_text())['all_frames']
        max_age = 20.
    else:
        cid = path.name.removesuffix('_memory.json').removeprefix('external_')
        meta = [json.loads(p.read_text()) for p in (HOME / 'frames').glob('*.json')]
        meta = sorted([m for m in meta if m['clip'] == cid], key=lambda m: m['frame'])
        max_age = 5.
    fs = [reconstruct(m) for m in meta]
    gate = selection['tracking_gates']['memory']
    result = track(fs, selection['representation'], 'memory', appearance_gate=gate, position_gate=gate,
                   max_age=max_age, memory_path=OUT / 'track_memory' / (path.stem + '.npz'))
    previous = json.loads(path.read_text())
    for a, b in zip(previous['frames'], result['frames']):
        assert [(o['local_id'], o['track_id']) for o in a['observations']] == [(o['local_id'], o['track_id']) for o in b['observations']]
    assert len(previous['frames']) == len(result['frames'])
    previous['saved_memory'] = result['saved_memory']
    save('tracks/' + path.name, previous)
    saved = np.load(result['saved_memory']['path'])
    assert len(saved['vectors']) == len(saved['track_ids']) == len(saved['roles'])
    assert np.isfinite(saved['vectors']).all()
    rows.append({'track_file': str(path), 'memory_file': result['saved_memory']['path'],
                 'vectors': len(saved['vectors']), 'replay_assignments_equal': True})
save('memory_persistence.json', rows)
print('PERSISTED', len(rows), 'memory banks; replay assignments unchanged')
