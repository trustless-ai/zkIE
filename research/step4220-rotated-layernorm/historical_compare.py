#!/usr/bin/env python3
"""Recompute logit/probability metrics from saved .18/.19 artifacts, no inference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from metrics import summary


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def compare(census, inverse, out):
    cases = sorted(p for p in census.iterdir() if p.is_dir() and (p/'logits-fp32.npy').exists())
    if not cases:
        raise ValueError('no saved census cases')
    rows, pins = [], {}
    for case in cases:
        files = {'fp32': case/'logits-fp32.npy', 'original': case/'logits-q24.npy',
                 'inverse': inverse/case.name/'logits-q24.npy', 'tokens': case/'tokens.npy'}
        arrays = {k: np.load(p, allow_pickle=False) for k, p in files.items()}
        if arrays['tokens'].ndim != 1:
            raise ValueError(f'{case.name}: tokens must be 1D')
        pins[case.name] = {k: {'file': f'{case.name}/{p.name}', 'sha256': sha(p)}
                           for k, p in files.items()}
        prior_summary = case/'summary.json'
        if prior_summary.exists():
            prior = json.loads(prior_summary.read_text())
            for key in ('fp32', 'original', 'tokens'):
                expected = prior.get('files', {}).get(files[key].name)
                if expected and expected != pins[case.name][key]['sha256']:
                    raise ValueError(f'{case.name}: historical hash mismatch {key}')
            pins[case.name]['original_summary_sha256'] = sha(prior_summary)
        for mode in ('original', 'inverse'):
            value = arrays[mode]
            if value.dtype.kind not in 'iuO':
                raise ValueError(f'{case.name}: expected Q24 integer {mode}')
            row = dict(case=case.name, length=int(arrays['tokens'].size), mode=mode,
                       **summary(value.astype(np.float64)/(1 << 24), arrays['fp32']))
            row.update({f'top{k}_overlap': v for k, v in row.pop('topk_overlap').items()})
            rows.append(row)
    metadata = {}
    for label, root in [('original', census), ('inverse', inverse)]:
        path = root/'manifest.json'
        if path.exists():
            data = json.loads(path.read_text())
            metadata[label] = {'manifest_sha256': sha(path), **{k: data[k] for k in
                ('checkpoint', 'weight_sha256', 'weights_sha256', 'table_hashes', 'source_files') if k in data}}
    out.mkdir(parents=True, exist_ok=True)
    (out/'historical-logits.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
    with (out/'historical-logits.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    manifest = dict(scope='Last effective token, all vocabulary; original FP32 reference shared by both histories',
                    inference_rerun=False, quantization='Q24 logits / 2^24', cases=pins, historical_metadata=metadata,
                    analysis_sources={p.name: sha(p) for p in [Path(__file__), Path(__file__).with_name('metrics.py')]})
    (out/'historical-pins.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--census18', type=Path, required=True)
    parser.add_argument('--inverse19', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = compare(args.census18, args.inverse19, args.out)
    print(json.dumps({'cases': len(rows)//2, 'rows': len(rows), 'inference_rerun': False}))


if __name__ == '__main__':
    main()
