"""Paired Herb62 ruler crop experiment using the existing Route A protocol."""
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DATA = ROOT / 'data/herb62'
sys.path.insert(0, str(DATA))
sys.path.insert(0, str(ROOT / 'scripts'))
import run_route_a_dinov3 as route


@torch.no_grad()
def extract(model, rows, crop_map, device):
    tf = route._route_a_transform()
    features, buf = [], []
    t0 = time.perf_counter()
    for i, row in enumerate(rows, 1):
        path = DATA / row['path'] if row['split'] == 'train' else DATA / 'inputs' / row['split'] / (route._ident(row) + '.png')
        with Image.open(path) as raw:
            image = (ImageOps.exif_transpose(raw) if row['split'] == 'train' else raw).convert('RGB')
            assert image.size == (1600, 1200), (path, image.size)
            buf.append(tf(image.crop((0, 0, image.width, crop_map[row['path']]))))
        if len(buf) == 32 or i == len(rows):
            features.append(model(torch.stack(buf).to(device)).float().cpu().numpy())
            buf.clear()
        if i % 200 == 0 or i == len(rows):
            print(f'{row["split"]}: {i}/{len(rows)} ({time.perf_counter()-t0:.1f}s)', flush=True)
    return np.concatenate(features).astype(np.float32)


def main():
    device = route._select_device('auto')
    rows = route._read_csv(DATA / 'split.csv')
    route._ensure_anonymous_inputs(rows)
    crop_map = {r['path']: int(r['bottom']) for r in route._read_csv(OUT / 'crop_manifest.csv')}
    assert len(crop_map) == len(rows) == 1545
    model, *_ = route._load_backbone('herbid_v5_1', device)
    splits = {s: [r for r in rows if r['split'] == s] for s in ('train','val','test')}
    for split in ('val','test'):
        splits[split].sort(key=route._ident)
    original = DATA / 'runs/herbid_v5_1_dinov3_base_lora_wise70/A'
    cache = {s: np.load(original / 'features' / (s + '.npz')) for s in splits}
    assert list(cache['train']['y']) == [int(r['class_id']) for r in splits['train']]
    for split in ('val','test'):
        assert cache[split]['ids'].tolist() == [route._ident(r) for r in splits[split]]
    cropped = {}
    for s, rr in splits.items():
        p = OUT / f'cropped_{s}.npz'
        cropped[s] = extract(model, rr, crop_map, device)
        np.savez_compressed(p, x=cropped[s], ids=[route._ident(r) for r in rr])
    del model
    val_y = np.array([int(r['class_id']) for r in splits['val']], dtype=np.int64)
    ids = {s: [route._ident(r) for r in splits[s]] for s in ('val','test')}
    report = {'protocol': 'Route A V5.1 frozen backbone, 224x224, seeds 42/43/44, 20 epochs, exact shared splits', 'device':str(device), 'original': [], 'cropped': []}
    for seed in (42,43,44):
        for variant, features in [('original', {s: z['x'] for s,z in cache.items()}), ('cropped', cropped)]:
            r = route._train_one_seed(seed, features['train'], cache['train']['y'], features['val'], val_y, features['test'], ids['val'], ids['test'], OUT / variant / str(seed), device)
            r.pop('test_metrics_path')
            report[variant].append(r)
        print(f'Seed {seed} completed', flush=True)
    for variant in ('original','cropped'):
        report[variant+'_summary'] = {f'{split}_{metric}': {'mean':statistics.mean(v[f'{split}_metrics'][metric] for v in report[variant]), 'sample_std':statistics.stdev(v[f'{split}_metrics'][metric] for v in report[variant])} for split in ('val','test') for metric in ('accuracy','macro_f1')}
    (OUT/'route_a_comparison.json').write_text(json.dumps(report, ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k.endswith('_summary')},indent=2),flush=True)

if __name__ == '__main__': main()
