"""Rebase only the temporal RoPE origin before any injection starts."""
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from safetensors import safe_open

torch.set_num_threads(4)
HOME = Path(__file__).resolve().parent
DATA = Path('@ROOT@/data/minimax_kv_memory_20261027')
CAR = Path('@ROOT@/src/minimax_car_hidden_seats/position_probe_20261018')
assert (DATA / 'source_capture/complete.json').exists()
for name in ['mid_24_28', 'late_44_48', 'midlate_24_48']:
    for p in (DATA / name).glob('audit_rank*.jsonl'):
        assert '"event": "injection"' not in p.read_text(), 'Cannot change memory after injection'
old, new = [torch.load(str(CAR / f'segment{s}/layer24_step48.generated.pt'), weights_only=True, mmap=True)
            ['mapping']['positions'] for s in [1, 2]]
torch.testing.assert_close(old[..., 1:], new[..., 1:], rtol=0, atol=0)
offset = float(new[0, 0, 0, 0] - old[0, 0, 0, 0])
torch.testing.assert_close(new[..., 0] - old[..., 0], torch.full_like(old[..., 0], offset), rtol=0, atol=1e-3)
weights = Path('@ROOT@/models/MiniMax-H3/FL2VA/transformer')
index = json.loads((weights / 'model.safetensors.index.json').read_text())
with safe_open(weights / index['weight_map']['rope.inv_freq'], framework='pt', device='cpu') as f:
    frequency = f.get_tensor('rope.inv_freq').float()
assert frequency.shape == (16,)
half_phase = torch.cat([offset*frequency, torch.zeros(32)])
phase = torch.cat([half_phase, half_phase])


def rotate(x, phase):
    a = x[..., :96].float()
    rotated_half = torch.cat([-a[..., 48:], a[..., :48]], dim=-1)
    return torch.cat([a*phase.cos() + rotated_half*phase.sin(), x[..., 96:].float()], dim=-1)


# Test the RoPE composition law independently of the captured values.
torch.manual_seed(4)
x = torch.randn(7, 2, 128)
base_half = torch.randn(48)
base_phase = torch.cat([base_half, base_half])
torch.testing.assert_close(rotate(rotate(x, base_phase), phase), rotate(x, base_phase+phase), atol=5e-4, rtol=5e-4)
raw_dir = DATA / 'memory_original_rope'
raw_dir.mkdir(exist_ok=True)
rows = []
files = sorted((DATA / 'source_capture').glob('memory_s*_r*.pt'))
assert len(files) == 100
for path in files:
    original = raw_dir / path.name
    if not original.exists():
        shutil.copy2(path, original)
    bank = torch.load(original, weights_only=True)
    assert 'time_origin_offset' not in bank
    key = bank['k']
    aligned = rotate(key, phase).to(key.dtype)
    assert torch.isfinite(aligned).all()
    norms = ((aligned.float().norm(dim=-1)-key.float().norm(dim=-1)).abs()/key.float().norm(dim=-1).clamp_min(1e-8))
    assert float(norms.max()) < .01
    bank['k'] = aligned
    bank['source_positions'] = bank['positions'].clone()
    bank['positions'][:, 0] += offset
    bank['time_origin_offset'] = offset
    bank['key_stage'] = 'source post-RoPE key rotated by target-minus-source temporal origin; spatial coordinates unchanged'
    tmp = path.with_suffix('.tmp')
    torch.save(bank, tmp)
    tmp.replace(path)
    rows.append({'file': str(path), 'max_relative_key_norm_change': float(norms.max())})
protocol = json.loads((HOME / 'protocol.json').read_text())
protocol['position_policy'] = 'shift source temporal RoPE origin by +919 to target origin; preserve within-clip time and spatial positions; rotate captured post-RoPE keys, V unchanged'
protocol['pre_injection_amendment'] = {'reason': 'source and target packed positions have different text-prefix offsets',
                                      'source_origin': float(old[0,0,0,0]), 'target_origin': float(new[0,0,0,0]),
                                      'temporal_shift': offset, 'no_injection_outputs_seen': True}
(HOME / 'protocol.json').write_text(json.dumps(protocol, indent=2, ensure_ascii=False))
(HOME / 'memory_alignment.json').write_text(json.dumps({'offset': offset, 'files': rows,
    'spatial_positions_equal': True, 'rope_composition_test_passed': True,
    'original_keys_preserved': str(raw_dir), 'note': 'bf16 recasting introduces small additional numerical error'}, indent=2))
print('ALIGNED', len(rows), 'banks; temporal origin shift', offset)
