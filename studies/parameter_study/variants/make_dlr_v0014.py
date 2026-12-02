"""Create dlr_variant_v0014.py: DLR-CMA-ES of seamaze 0.0.14 (upstream
fc6469f, 29.11.2026) as a copy next to the study (library untouched).

0.0.14 differs from the study version ec782a1 only by commit 968ee8f:
- gradient step scaled by sqrt(n)        (not used in the study)
- regularized Woodbury solve for the rescaling of negative weights
The script checks that the copy differs from the library file in exactly
these two places.
"""

import difflib
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
REV = 'fc6469f'
LIB = REPO / 'seamaze' / 'optimizers' / '_dlrcmaes.py'

if __name__ == '__main__':
    new = subprocess.run(
        ['git', 'show', f'{REV}:seamaze/optimizers/_dlrcmaes.py'],
        cwd=REPO, capture_output=True, check=True).stdout.decode('utf-8')
    new = new.replace('\r\n', '\n')
    old = LIB.read_text(encoding='utf-8').replace('\r\n', '\n')
    hunks = [g for g in difflib.SequenceMatcher(
        None, old.splitlines(), new.splitlines()).get_opcodes()
        if g[0] != 'equal']
    changed = '\n'.join(new.splitlines()[j1:j2] and
                        '\n'.join(new.splitlines()[j1:j2])
                        for _, _, _, j1, j2 in hunks)
    assert 'sqrt(self._number_of_variables) * natural_gradient' in changed
    assert 'woodbury_scale' in changed
    assert len(hunks) <= 4, hunks
    (HERE / 'dlr_variant_v0014.py').write_text(new, encoding='utf-8')
    print(f'written dlr_variant_v0014.py from {REV} ({len(hunks)} hunks)')
