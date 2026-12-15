"""Git clean filter: the committed notebook has no outputs and no home-directory paths."""
import json
import sys
from pathlib import Path

HOME = str(Path.home())

nb = json.load(sys.stdin)
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        cell['outputs'], cell['execution_count'] = [], None
    cell['source'] = [line.replace(HOME, '~') for line in cell['source']] if isinstance(cell['source'], list) else cell['source'].replace(HOME, '~')
    cell.get('metadata', {}).pop('execution', None)
json.dump(nb, sys.stdout, indent=1, ensure_ascii=False)
sys.stdout.write('\n')
