"""Audit step/layer/rank coverage and paired old/new memory equality."""
import json
from pathlib import Path

import torch

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OLD = Path('@ROOT@/data/minimax_kv_memory_20261027')
checks = 0
for step in range(24, 49):
    for rank in range(4):
        new = torch.load(DATA / 'source_multi_aligned' / f'memory_l24_s{step:02d}_r{rank}.pt', weights_only=True)
        old = torch.load(OLD / 'source_capture' / f'memory_s{step:02d}_r{rank}.pt', weights_only=True)
        for key in ['k', 'v', 'positions']:
            torch.testing.assert_close(new[key], old[key], rtol=0, atol=0)
        checks += 1

results = {'matching_old_layer24_banks': checks, 'variants': {}}
plan = json.loads((ROOT / 'round2.json').read_text())
for worker in plan['workers']:
    for spec in worker:
        folder = DATA / spec['name']
        if not (folder / 'complete.json').exists():
            continue
        expected = {(layer, step) for layer in spec['layers'] for step in spec['steps']}
        for rank in range(4):
            records = [json.loads(line) for line in (folder / f'audit_rank{rank}.jsonl').read_text().splitlines()]
            injections = [r for r in records if r['event'] == 'injection']
            assert len(injections) == len(expected)
            assert {(r['layer'], r['step']) for r in injections} == expected
            assert len([r for r in records if r['event'] == 'memory_read']) == len(expected)
        results['variants'][spec['name']] = {'layer_step_pairs_per_rank': len(expected), 'ranks': 4}
(ROOT / 'multi_verification.json').write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
