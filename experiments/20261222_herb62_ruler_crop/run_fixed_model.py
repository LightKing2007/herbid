"""Evaluate a fixed HerbID model on paired original and ruler-cropped test images."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from exp_research_upgrades import (
    V52_BUNDLE, PRETRAINED, HERB62_ROOT, _macro_f1_subset,
    load_bundle, VisionFeatureBackbone, apply_backbone_patch, select_device,
    _eval_transform, _make_dual_views, _l2_normalize, _knn_class_probs,
    TemperatureScaler, PostFusionCalibrator,
)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('v5.1','v5.2'), default='v5.2')
    args = parser.parse_args()
    bundle_path = ROOT / 'models/herbid_v5.1_dinov3b_320_423cls' if args.model == 'v5.1' else V52_BUNDLE
    prefix = 'v51_fixed_model' if args.model == 'v5.1' else 'fixed_model'
    b = load_bundle(bundle_path)
    labels = b['labels']
    label_to_idx = {c:i for i,c in enumerate(labels)}
    with (HERB62_ROOT/'split.csv').open(encoding='utf-8-sig') as f:
        samples = [(HERB62_ROOT/r['path'], r['class_name'], label_to_idx.get(r['class_name'], -1))
                   for r in csv.DictReader(f) if r['split'] == 'test']
    with (OUT/'crop_manifest.csv').open() as f:
        bottoms = {r['path']: int(r['bottom']) for r in csv.DictReader(f)}
    device = select_device()
    model = VisionFeatureBackbone(b['backbone_name'], pretrained=True, local_weights_path=PRETRAINED)
    apply_backbone_patch(model, b['backbone_patch_state_dict'])
    model = model.to(device).eval()
    size = int(b['img_size'])
    tf = _eval_transform(size)
    bank = _l2_normalize(b['train_embeds_norm'].astype(np.float32))
    y = np.array([s[2] for s in samples])
    n_cls = len(labels)
    covered = y >= 0
    assert len(samples) == 155
    pred, result = {}, {'n': len(samples), 'device':str(device), 'model':bundle_path.name, 'covered_n':int(covered.sum()), 'covered_classes':len(np.unique(y[covered])), 'uncovered_classes':sorted({name for _,name,c in samples if c < 0})}
    for variant in ('original','cropped'):
        buf, output = [], []
        for i,(path, _, _) in enumerate(samples, 1):
            with Image.open(path) as im:
                rgb = ImageOps.exif_transpose(im).convert('RGB')
                if variant == 'cropped':
                    rgb = rgb.crop((0,0,rgb.width,bottoms[str(path.relative_to(HERB62_ROOT))]))
                buf.extend(tf(view) for view in _make_dual_views(rgb, size))
            if len(buf) >= 32 or i == len(samples):
                features = model(torch.stack(buf).to(device)).float().cpu().numpy()
                views = _l2_normalize(features).reshape(-1,2,features.shape[-1])
                output.append(_l2_normalize(.65*views[:,0]+.35*views[:,1]))
                buf.clear()
        emb = np.concatenate(output)
        p = TemperatureScaler(temperature=float(b['temperature'])).predict_proba(b['clf'].decision_function(emb))
        ret, _, _ = _knn_class_probs(emb, bank, b['train_y'], n_cls, k=int(b['knn_k']), tau=float(b['knn_tau']))
        fused = PostFusionCalibrator(alpha_retrieval=float(b['alpha_retrieval']), post_temp=float(b['post_fusion_temp'])).transform(p,ret)
        order = np.argsort(-fused,axis=1)
        pred[variant] = order[:,0]
        correct = order[:,0] == y
        top5 = np.any(order[:,:5] == y[:,None], axis=1)
        result[variant] = {
            'correct':int(correct.sum()), 'top1':float(correct.mean()), 'top5':float(top5.mean()),
            'covered_correct':int(correct[covered].sum()), 'covered_top1':float(correct[covered].mean()),
            'covered_top5':float(top5[covered].mean()), 'macro_f1_covered':_macro_f1_subset(y[covered],order[covered,0],np.unique(y[covered])),
        }
        print(variant,result[variant],flush=True)
    result['correct_to_wrong'] = int(np.sum((pred['original']==y)&(pred['cropped']!=y)))
    result['wrong_to_correct'] = int(np.sum((pred['original']!=y)&(pred['cropped']==y)))
    with (OUT/f'{prefix}_predictions.csv').open('w',newline='') as f:
        writer = csv.writer(f);writer.writerow(['path','true','original','cropped'])
        for i,(path,name,_) in enumerate(samples):
            writer.writerow([str(path.relative_to(HERB62_ROOT)),name,labels[pred['original'][i]],labels[pred['cropped'][i]]])
    (OUT/f'{prefix}_comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
