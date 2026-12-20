"""Materialize a separate research tree without touching archived measurements."""
import argparse
import json
from pathlib import Path
import re
import shutil

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('directory', type=Path, help='new absolute or relative directory on Linux')
args = parser.parse_args()
dest = args.directory.expanduser().resolve()
source = Path(__file__).resolve().parent / 'research'
if dest.exists() or source in dest.parents or not re.fullmatch(r'/[\w./-]+', str(dest)):
    parser.error('Choose a new directory outside research, using letters, numbers, dash, slash, dot or underscore.')
shutil.copytree(source, dest)
for p in dest.rglob('*'):
    if p.suffix in ('.json', '.py'):
        original = p.read_text(encoding='utf-8')
        text = original.replace('@ROOT@', str(dest))
        if text != original:
            p.write_text(text, encoding='utf-8')
        if p.suffix == '.py':
            compile(text, str(p), 'exec')
        else:
            json.loads(text)
for rel in ('runtime', 'models', 'data/minimax_kv_memory_20261027',
            'data/minimax_people_transfer_20261025/expansion_20261026/logs'):
    (dest / rel).mkdir(parents=True, exist_ok=True)
print('Prepared', dest, 'without starting training or generation.')
