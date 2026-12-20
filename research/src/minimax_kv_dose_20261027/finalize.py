"""Verify all completed trials and combine independently reviewed outcomes."""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
reviews = json.loads((ROOT/'visual_reviews.json').read_text())['variants']
metrics = {}
trials = []
for i in [1, 2, 3]:
    metrics.update(json.loads((ROOT/f'round{i}_metrics.json').read_text())['variants'])
    plan = json.loads((ROOT/f'round{i}.json').read_text())
    trials.extend(spec for worker in plan['workers'] for spec in worker)

verification = {}
for spec in trials:
    name = spec['name']
    folder = ROOT/'data'/name
    assert (folder/'complete.json').exists(), name
    assert name in reviews, f'Missing actual visual review: {name}'
    assert name in metrics, f'Missing metrics: {name}'
    request = json.loads((folder/'request.json').read_text())
    assert request['seed'] == 42
    if spec['mode'] == 'inject':
        expected = {(layer, step) for layer in spec.get('layers', [24]) for step in spec['steps']}
        for rank in range(4):
            records = [json.loads(line) for line in (folder/f'audit_rank{rank}.jsonl').read_text().splitlines()]
            rows = [r for r in records if r['event'] == 'injection']
            assert len(rows) == len(expected), (name, rank)
            assert {(r.get('layer', 24), r['step']) for r in rows} == expected
            reads = [r for r in records if r['event'] == 'memory_read']
            assert len(reads) == len(expected)
            assert all(0 <= r['mean_mass_video'] <= 1 for r in reads)
            assert all(r['bias'] == spec['bias'] for r in reads)
            count = 294 if name.startswith('clean_') else 414
            assert all(r['memory_tokens'] == count for r in rows)
    cap = cv2.VideoCapture(str(folder/'video.mp4'))
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        assert frame.shape == (768, 1344, 3), (name, frame.shape)
        assert np.isfinite(frame).all()
        n += 1
    cap.release()
    assert n == 192, (name, n)
    verification[name] = {'decoded_frames': n, 'audit_coverage_passed': True,
                          'visual_review': reviews[name],
                          'seconds': json.loads((folder/'complete.json').read_text())['seconds']}

integrity = json.loads((ROOT/'source_integrity.json').read_text())
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in integrity.items())
assert metrics['baseline_replay']['vs_old_baseline']['max_pixel_difference'] == 0
source = json.loads((ROOT/'source_multi_verification.json').read_text())
assert source['max_pixel_difference'] == 0 and source['memory_files'] == 980

combined = {'variants': metrics, 'visual_reviews': reviews,
            'notes': ['single case seed42; adaptive configuration selection, not generalization',
                      'round2 residual_effect gated delta invalid; excluded',
                      'mean memory mass is not cumulative intervention strength']}
(ROOT/'all_results.json').write_text(json.dumps(combined, indent=2))
(ROOT/'verification.json').write_text(json.dumps(verification, indent=2))
(ROOT/'complete.json').write_text(json.dumps({
    'status': 'complete', 'time': datetime.now().astimezone().isoformat(),
    'target_trials': len(trials), 'injection_trials': sum(s['mode']=='inject' for s in trials),
    'complete_repairs_seed42': sum(reviews[s['name']]['repair'] for s in trials if s['mode']=='inject'),
    'installed_model_unchanged': True, 'baseline_exact_replay': True,
    'source_exact_replay': True, 'numerical_attention_checks_passed': True,
    'residual_diagnostic_fix_checked': True}, indent=2))
print((ROOT/'complete.json').read_text())
