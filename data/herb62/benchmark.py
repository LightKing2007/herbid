"""Run from the directory containing classes.csv. Python 3.9+."""
import argparse, csv, hashlib, json, statistics
from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parent
counts = {'train':1081, 'val':309, 'test':155}

def check(ok, msg):
    if not ok:
        raise SystemExit(msg)

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def save(path, header, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(path, obj)

def ident(r):
    return hashlib.sha256(('herb62-v1-'+r['sha256']).encode()).hexdigest()[:20]

classes = read(root/'classes.csv')
rows = read(root/'split.csv')
names = {r['class_id']:r['class_name'] for r in classes}
check(list(names)==list(map(str,range(62))) and len(classes)==len(set(names.values()))==62, '类别映射异常')
check(Counter(r['split'] for r in rows)==counts and len({ident(r) for r in rows})==1545, '数量异常或重复')
for r in rows:
    check(names[r['class_id']]==r['class_name'] and Path(r['path']).parts[:2]==(r['split'],r['class_name']),r['path'])
for s in counts:
    totals=Counter(r['class_id'] for r in rows if r['split']==s)
    check(all(totals[c['class_id']]==int(c[s])>0 for c in classes),s)

def prepare():
    from PIL import Image, ImageOps
    paths={r['path'] for r in rows}
    check(paths=={f.relative_to(root).as_posix() for s in counts for f in (root/s).rglob('*') if f.suffix.lower() in ('.jpg','.jpeg','.png','.webp','.bmp','.tiff','.tif')},'图片目录与清单不符')
    for r in rows:
        file=root/r['path']
        check(hashlib.sha256(file.read_bytes()).hexdigest()==r['sha256'],str(file))
        if r['split']=='train':
            continue
        folder=root/'inputs'/r['split']
        folder.mkdir(parents=True,exist_ok=True)
        with Image.open(file) as im:
            rgb=ImageOps.exif_transpose(im).convert('RGB')
            rgb.info.clear()
            rgb.save(folder/(ident(r)+'.png'),compress_level=1)
    for s in ('val','test'):
        ids=sorted(ident(r) for r in rows if r['split']==s)
        check(sorted(f.name for f in (root/'inputs'/s).iterdir())==[i+'.png' for i in ids], 'inputs 目录有额外文件')
        save(root/(s+'_template.csv'),['image_id','pred_id'],((i,'') for i in ids))
    print('OK',counts)

def score(s, file):
    truth={ident(r):r['class_id'] for r in rows if r['split']==s}
    data=read(file)
    check(len(data)==len(truth) and {r['image_id'] for r in data}==set(truth),'ID 缺失、重复、集合错误或有额外行')
    pred={r['image_id']:r['pred_id'].strip() for r in data}
    check(set(pred.values())<=set(names)|{'-1'}, '预测必须是 0 到 61 或 -1')
    cm=Counter((t,pred[k]) for k,t in truth.items())
    details=[]
    for c in names:
        tp=cm[c,c]
        n=sum(v for (a,b),v in cm.items() if a==c)
        m=sum(v for (a,b),v in cm.items() if b==c)
        details.append([c,names[c],n,tp,tp/m if m else 0,tp/n,2*tp/(m+n)])
    out=file.parent/(file.stem+'_'+s+'_scores')
    out.mkdir(exist_ok=True)
    save(out/'per_class.csv',['id','name','support','correct','precision','recall','f1'],details)
    cols=list(names)+['-1']
    save(out/'confusion.csv',['true_id/pred_id']+cols,([c]+[cm[c,j] for j in cols] for c in names))
    correct=sum(cm[c,c] for c in names)
    result=dict(split=s,n=len(truth),correct=correct,invalid=list(pred.values()).count('-1'),accuracy=correct/len(truth))
    for j,metric in enumerate(['macro_precision','macro_recall','macro_f1'],4):
        result[metric]=statistics.mean(d[j] for d in details)
    dump(out/'metrics.json',result)

parser=argparse.ArgumentParser()
sub=parser.add_subparsers(dest='cmd', required=True)
sub.add_parser('prepare')
p=sub.add_parser('score')
p.add_argument('split',choices=['val','test'])
p.add_argument('file',type=Path)
p=sub.add_parser('summary')
p.add_argument('files',type=Path,nargs=3)
args=parser.parse_args()
if args.cmd=='prepare':
    prepare()
elif args.cmd=='score':
    score(args.split,args.file)
else:
    check(len({f.resolve() for f in args.files})==3,'请提供三个不同的评分文件')
    results=[json.loads(f.read_text(encoding='utf-8')) for f in args.files]
    check(all(r['split']=='test' and r['n']==155 for r in results),'仅汇总测试集')
    report={}
    for k in ['accuracy','macro_precision','macro_recall','macro_f1','invalid']:
        values=[r[k] for r in results]
        report[k]=dict(mean=statistics.mean(values),sample_std=statistics.stdev(values))
    dump(Path('summary.json'),report)
