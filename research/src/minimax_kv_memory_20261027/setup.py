import hashlib
import json
from pathlib import Path
import numpy as np

HOME = Path(__file__).resolve().parent
DATA = Path('@ROOT@/data/minimax_kv_memory_20261027')
OLD = Path('@ROOT@/src/minimax_temporal_memory_20261027')
CAR = Path('@ROOT@/src/minimax_car_hidden_seats')
DATA.mkdir(parents=True, exist_ok=True)
(HOME / 'figures').mkdir(exist_ok=True)
if not (HOME / 'data').exists():
    (HOME / 'data').symlink_to(DATA, target_is_directory=True)
car = json.loads((OLD / 'car_results.json').read_text())
source = [f for f in car['all_frames'] if f['segment'] == 1]
selected, indices, labels = [], [], []
for nominal in [24, 48, 72]:
    frame = min(source, key=lambda f: abs(f['local_frame'] - nominal))
    path = Path('@ROOT@/data/minimax_temporal_memory_20261027/propagation') / f'car_queue_{frame["key"]}.npy'
    mask = np.load(path)
    grid = mask[::4, ::4]
    assert np.array_equal(grid.repeat(4, 0).repeat(4, 1), mask)
    cells = np.flatnonzero(grid.reshape(-1) > 0)
    indices.extend((frame['time_index'] * 1008 + cells).tolist())
    labels.extend(grid.reshape(-1)[cells].tolist())
    selected.append({'frame': frame['local_frame'], 'time_index': frame['time_index'],
                     'label_path': str(path), 'label_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                     'counts': {str(i): int((grid == i).sum()) for i in [1, 2, 3]},
                     'source': frame['source']})
assert len(set(indices)) == len(indices) and len(indices) > 0
protocol = {'status': 'planned_before_generation', 'layer_zero_based': 24,
            'capture_steps': list(range(24, 49)),
            'variants': {'mid_24_28': list(range(24, 29)), 'late_44_48': list(range(44, 49)),
                         'midlate_24_48': list(range(24, 49))},
            'memory_frames': selected, 'memory_tokens': len(indices),
            'generated_grid_flat_indices': indices, 'person_labels': labels,
            'seed': 42, 'training': False,
            'position_policy': 'preserve source post-RoPE keys and their original t,y,x coordinates; no temporal remapping',
            'injection': 'one concatenated-KV softmax per query; append memory only to document containing generated video; all modalities in that document can read it',
            'selection': 'existing queue-propagated masks nearest source frames 24,48,72; no new target GT; no identity or door coordinate guidance',
            'limitations': 'single case and seed; source-time RoPE retained; no claim of learned cross-shot memory'}
(HOME / 'protocol.json').write_text(json.dumps(protocol, indent=2, ensure_ascii=False))
for seg in [1, 2]:
    request = json.loads((CAR / f'position_probe_20261018/segment{seg}/request.json').read_text())
    (HOME / f'request_segment{seg}.json').write_text(json.dumps(request, indent=2))
print('Memory tokens:', len(indices), 'frames:', [(s['frame'], s['counts']) for s in selected])
