import hashlib
import json
from pathlib import Path
import re
from PIL import Image

HOME = Path(__file__).resolve().parent
for path, digest in json.loads((HOME / 'source_integrity.json').read_text()).items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
verification = json.loads((HOME / 'verification.json').read_text())
for name in ['source_capture', 'baseline_replay']:
    assert verification['video_comparisons'][name]['decoded_frames_exact']
for name in ['mid_24_28', 'late_44_48', 'midlate_24_48']:
    assert verification['video_comparisons'][name]['max_absolute_RGB_0_255'] > 0
    audit = verification['hook_audits'][name]
    assert all(r['kv_tokens'] - r['q_tokens'] == 414 for r in audit if r['event'] == 'injection')
alignment = json.loads((HOME / 'memory_alignment.json').read_text())
assert alignment['offset'] == 919 and len(alignment['files']) == 100
figures = list((HOME / 'figures').glob('*.png'))
for path in figures:
    with Image.open(path) as im:
        im.verify()
for name in ['FINDINGS_ZH.md', 'VISUAL_REVIEW_ZH.md']:
    text = (HOME / name).read_text()
    for target in re.findall(r'\]\(([^)]+)\)', text):
        if target == 'complete.json':
            continue  # This verification record is written only after all checks pass.
        if not target.startswith('https://'):
            assert (HOME / target.split('#')[0]).exists(), target
result = {'installed_model_code_unchanged': True, 'source_and_baseline_replay_exact': True,
          'three_variants_changed_pixels': True, 'memory_token_count_checked': True,
          'position_alignment_checked': True, 'decoded_png_count': len(figures),
          'report_links_valid': True, 'status': 'complete'}
(HOME / 'complete.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
