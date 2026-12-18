#!/usr/bin/env python3
"""Offline table error study, not a proof or native Exp capture."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture-root', required=True, type=Path)
    p.add_argument('--output-json', required=True, type=Path)
    p.add_argument('--table-min', type=int, default=-192)
    p.add_argument('--fractional-bits', type=int, nargs='+', default=[4, 8, 12])
    a = p.parse_args()
    if not a.capture_root.is_dir() or a.output_json.exists():
        p.error('capture root must exist and output must be new')
    if a.capture_root.resolve() in a.output_json.resolve().parents:
        p.error('output must be outside capture root')
    if not -1024 <= a.table_min <= -1:
        p.error('table minimum must be in [-1024, -1], maximum is fixed at zero')
    if not 1 <= len(a.fractional_bits) <= 8 or len(set(a.fractional_bits)) != len(a.fractional_bits) or any(b < 0 or b > 16 for b in a.fractional_bits):
        p.error('choose 1..8 distinct fractional bit counts in [0,16]')
    if max((-a.table_min * (1 << b)) + 1 for b in a.fractional_bits) > 2_000_001:
        p.error('candidate table exceeds resource limit')
    import numpy as np
    index_path = a.capture_root / 'index.json'
    index = json.loads(index_path.read_text())
    cases = index['cases']
    if len(cases) != 8 or len({c['name'] for c in cases}) != 8:
        raise ValueError('expected eight distinct captured cases')
    report = {
        'scope': 'Post-hoc numerical study only: no production policy, no proof, no captured native Exp.',
        'reference': 'math.exp on float64 post-hoc score minus row maximum; original score was float32',
        'capture_index_sha256': sha256(index_path),
        'table_min': a.table_min, 'table_max': 0, 'fractional_bits': a.fractional_bits,
        'table_value_type': 'IEEE binary64',
        'cases': [],
    }
    tables = {}
    for bits in a.fractional_bits:
        scale = 1 << bits
        n = -a.table_min * scale + 1
        tables[bits] = np.asarray([math.exp(a.table_min + i / scale) for i in range(n)], dtype=np.float64)
    for c in cases:
        name = c['name']
        if not name or '/' in name or name in ('.', '..'):
            raise ValueError('invalid case name')
        capture = a.capture_root / name / 'attention.npz'
        if sha256(capture) != c['capture_npz_sha256']:
            raise ValueError('captured array digest mismatch: ' + name)
        n = c['token_count']
        observations = []
        coordinates = []
        with np.load(capture, allow_pickle=False) as archive:
            for layer in range(12):
                scores = archive[f'layer_{layer:02d}_scores']
                if scores.dtype != np.float32 or scores.shape != (1, 12, n, n):
                    raise ValueError('unexpected source array')
                for head in range(12):
                    for row in range(n):
                        values = scores[0, head, row, :row + 1].astype(np.float64)
                        if not np.isfinite(values).all():
                            raise ValueError('nonfinite causal score')
                        shifted = values - float(values.max())
                        observations.extend(shifted.tolist())
                        coordinates.extend((layer, head, row, column) for column in range(row + 1))
        xs = np.asarray(observations, dtype=np.float64)
        reference = np.asarray([math.exp(float(x)) for x in xs], dtype=np.float64)
        in_range = (xs >= a.table_min) & (xs <= 0)
        valid_positions = np.flatnonzero(in_range)
        result = {'name': name, 'token_sha256': c['token_sha256'], 'capture_npz_sha256': c['capture_npz_sha256'], 'observations': int(xs.size), 'out_of_range_count': int((~in_range).sum()), 'first_out_of_range': [], 'tables': []}
        for i in np.flatnonzero(~in_range)[:32]:
            layer, head, row, column = coordinates[int(i)]
            result['first_out_of_range'].append({'layer': layer, 'head': head, 'row': row, 'column': column, 'shifted': float(xs[i])})
        if valid_positions.size == 0:
            raise ValueError('no in-range observations: ' + name)
        for bits, table in tables.items():
            scale = 1 << bits
            u = (xs[in_range] - a.table_min) * scale
            # Tie behavior is an experimental implementation detail, not policy.
            nearest_index = np.rint(u).astype(np.int64)
            lower = np.floor(u).astype(np.int64)
            upper = np.minimum(lower + 1, len(table) - 1)
            alpha = u - lower
            approximations = {'nearest': table[nearest_index], 'linear': table[lower] + alpha * (table[upper] - table[lower])}
            entry = {'fractional_bits': bits, 'entries': len(table), 'table_bytes': int(table.nbytes), 'in_range_count': int(valid_positions.size), 'methods': {}}
            for method, approximate in approximations.items():
                error = np.abs(approximate - reference[in_range])
                where = int(valid_positions[int(error.argmax())])
                layer, head, row, column = coordinates[where]
                entry['methods'][method] = {'max_absolute_error': float(error.max()), 'mean_absolute_error': float(error.mean()), 'worst': {'layer': layer, 'head': head, 'row': row, 'column': column, 'shifted': float(xs[where]), 'reference': float(reference[where]), 'approximation': float(approximate[int(error.argmax())])}}
            result['tables'].append(entry)
        report['cases'].append(result)
        print(name, 'done', flush=True)
    # Explicit endpoint-adjacent negative controls, never inserted into captured data.
    edges = [math.nextafter(float(a.table_min), -math.inf), float(a.table_min), math.nextafter(float(a.table_min), math.inf), math.nextafter(0.0, -math.inf), 0.0, math.nextafter(0.0, math.inf)]
    report['synthetic_boundary_checks'] = [{'input': x, 'in_range': a.table_min <= x <= 0, 'math_exp': math.exp(x)} for x in edges]
    with a.output_json.open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')

if __name__ == '__main__':
    main()
