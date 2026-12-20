"""Source-only diagnostic filtering: keep red and near-side blue body tokens."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parent
OLD = Path('@ROOT@/src/minimax_kv_memory_20261027')
protocol = json.loads((OLD / 'protocol.json').read_text())
indices = np.asarray(protocol['generated_grid_flat_indices'])
labels = np.asarray(protocol['person_labels'])
x = ((indices % 42) + .5) / 42
y = (((indices // 42) % 24) + .5) / 24
# This manually chosen source ROI excludes the far-side gray actor. It is
# deliberately recorded as auxiliary information, not automatic segmentation.
keep = (labels == 1) | ((labels == 2) & (x >= .32) & (x <= .60) & (y >= .35))
selected = torch.from_numpy(np.flatnonzero(keep))
out = ROOT / 'data/source_clean_aligned'
out.mkdir(exist_ok=False)
for step in range(24):
    for rank in range(4):
        name = f'memory_l24_s{step:02d}_r{rank}.pt'
        bank = torch.load(ROOT / 'data/source_multi_aligned' / name, weights_only=True)
        for key in ['k', 'v', 'positions', 'source_positions', 'source_rows']:
            bank[key] = bank[key].index_select(0, selected)
        bank['person_labels'] = labels[keep].tolist()
        bank['selection_note'] = 'Source-only manual blue-body ROI; red propagated tokens unchanged; far gray excluded.'
        torch.save(bank, out / name)

summary = {'source': 'same original 414 tokens, no new tokens or target information',
           'manual_source_roi': {'blue_x': [.32, .60], 'blue_y': [.35, 1.]},
           'total_before': len(labels), 'total_after': int(keep.sum()),
           'counts_after': {str(i): int(((labels == i) & keep).sum()) for i in [1, 2, 3]},
           'indices_in_original_bank': selected.tolist(),
           'limitation': 'Manual source filtering and fewer tokens are confounded; not a learned selector.'}
(ROOT / 'clean_memory_protocol.json').write_text(json.dumps(summary, indent=2))
canvas = Image.new('RGB', (896, 840), 'white')
draw = ImageDraw.Draw(canvas)
for row, info in enumerate(protocol['memory_frames']):
    source = np.array(Image.open(info['source']).convert('RGB'))
    for col, selected_mask in enumerate([np.ones(len(indices), dtype=bool), keep]):
        overlay = source.copy()
        for token, label, use in zip(indices, labels, selected_mask):
            if not use or token // (24 * 42) != info['time_index']:
                continue
            yy, xx = divmod(int(token % (24 * 42)), 42)
            color = np.array({1: [245, 55, 55], 2: [35, 120, 255], 3: [245, 205, 35]}[int(label)])
            patch = overlay[yy*32:(yy+1)*32, xx*32:(xx+1)*32]
            patch[:] = (.45*patch + .55*color).astype(np.uint8)
        canvas.paste(Image.fromarray(overlay).resize((448,256)), (448*col,280*row+24))
        draw.text((448*col+5,280*row+5), f'f{info["frame"]:03d} ' + ['original', 'source-clean diagnostic'][col], fill='black')
canvas.save(ROOT / 'figures/source_clean_selection.jpg', quality=95)
print(json.dumps(summary, indent=2))
