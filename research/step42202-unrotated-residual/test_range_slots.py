"""Local regression using the actual capacity.py estimator and archived LN bounds.

No checkpoint imports or model execution. --write regenerates only the slot CSV.
"""
import ast
import csv
import io
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
CSV = ROOT / 'results/range-slot-estimate.csv'


def generated_rows():
    tree = ast.parse((ROOT / 'capacity.py').read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    loops = [n for n in main.body if isinstance(n, ast.For)
             and isinstance(n.target, ast.Name) and n.target.id == 'bucket']
    assert len(loops) == 1, 'Expected the actual slot-estimate loop'
    archived = {r['input_bits']: r for r in json.loads((ROOT / 'results/static-ln.json').read_text())}
    namespace = {'costs': [], 'ln_bounds': archived.__getitem__}
    exec(compile(ast.Module(body=loops, type_ignores=[]), str(ROOT / 'capacity.py'), 'exec'), namespace)
    return namespace['costs']


def serialized_rows(rows):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


class RangeSlotTests(unittest.TestCase):
    def test_bucket_and_width_cross_product(self):
        rows = generated_rows()
        self.assertEqual([(r['bucket'], r['input_bits'], r['sqrt_bits']) for r in rows],
                         [(t, b, s) for t in (16, 64, 512, 1024)
                          for b, s in ((16, 40), (19, 48), (25, 58))])

    def test_domains_and_key_counts(self):
        for row in generated_rows():
            t, b, sq = row['bucket'], row['input_bits'], row['sqrt_bits']
            lanes = t * 256 if t == 16 else t
            self.assertEqual(row['input_and_mean_bits'], b * t * 769)
            self.assertEqual(row['sqrt_five_column_range_bits'], lanes * (2 * sq + 3 * (sq // 2) + 2))
            self.assertEqual(row['conditional_common_floor_quotient_remainder_bits'], 2 * t * 768 * 34)

    def test_published_csv_matches_generator(self):
        self.assertEqual(CSV.read_text(), serialized_rows(generated_rows()))


if __name__ == '__main__':
    if '--write' in sys.argv:
        sys.argv.remove('--write')
        CSV.write_text(serialized_rows(generated_rows()))
    unittest.main()
