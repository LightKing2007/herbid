import csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
DATA = ROOT / 'data/herb62'


def ruler_crop(image, start=145):
    gray = np.asarray(image.convert('L').resize((400, 300)), dtype=np.float32)
    grad = gray[2:] - gray[:-2]
    xs = np.arange(8, 392, 3)
    ys = np.arange(start, 278)
    scores = []
    for slope in range(-22, 23):
        offset = np.rint((xs - 199.5) * slope / 399).astype(int)
        values = grad[ys[:, None] + offset, xs]
        # Consistent signed horizontal edge spanning the field of view.
        scores.append(np.maximum(np.mean(np.maximum(values, 0), axis=1) - np.mean(np.maximum(-values, 0), axis=1),
                                 np.mean(np.maximum(-values, 0), axis=1) - np.mean(np.maximum(values, 0), axis=1)))
    s, y = np.unravel_index(np.argmax(scores), (45, len(ys)))
    slope = s - 22
    center = int(ys[y]) + 1
    bottom = int((center - abs(slope) / 2 - 3) * image.height / 300)
    score = float(scores[s][y])
    if score < 50 and start == 145:
        return ruler_crop(image, start=95)
    return bottom, score, slope, center


def main():
    rows = list(csv.DictReader((DATA / 'split.csv').open(encoding='utf-8-sig')))
    results = []
    for r in rows:
        with Image.open(DATA / r['path']) as raw:
            im = ImageOps.exif_transpose(raw).convert('RGB')
            bottom, score, slope, center = ruler_crop(im)
        results.append(dict(path=r['path'], split=r['split'], class_name=r['class_name'], bottom=bottom, score=round(score, 3), slope=slope, center=center))
    with (OUT/'crop_manifest.csv').open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=results[0].keys());w.writeheader();w.writerows(results)
    for name, selection in [('low_score',sorted(results,key=lambda r:r['score'])[:48]),('early_cut',sorted(results,key=lambda r:r['bottom'])[:48]),('late_cut',sorted(results,key=lambda r:-r['bottom'])[:48])]:
        canvas=Image.new('RGB',(1200,8*170),'white'); d=ImageDraw.Draw(canvas)
        for i,r in enumerate(selection):
            with Image.open(DATA/r['path']) as raw:
                im=ImageOps.exif_transpose(raw).convert('RGB'); im.thumbnail((192,144))
            x=i%6*200;y=i//6*170;canvas.paste(im,(x,y)); yy=y+int(r['bottom']*im.height/1200);d.line((x,yy,x+im.width,yy),fill='red',width=2);d.text((x,y+144),f"{r['bottom']} / {r['score']:.1f}",fill='black')
        canvas.save(OUT/f'{name}.jpg')
    print('crop heights', np.quantile([r['bottom'] for r in results],[0,.01,.1,.5,.9,.99,1]), 'score', np.quantile([r['score'] for r in results],[0,.01,.1,.5,1]))

if __name__=='__main__':main()
