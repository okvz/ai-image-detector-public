"""Evaluate actual Stage1 routing followed by only the selected Stage2 branch."""
import argparse
import csv
import datetime
import hashlib
import json
import sys
from pathlib import Path

from PipelineMetrics import CLASSES, classify, summarize

PROJECT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = PROJECT.parent / 'Dataset/Hierarchical_External2000_20261203'

def file_sha256(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()

def load_manifest(data, limit=None):
    root = data.resolve()
    with (root/'manifest.csv').open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError('通しテストのmanifestが空です。')
    seen = set()
    hashes = set()
    for row in rows:
        label = row.get('domain','')+'_'+row.get('authenticity','')
        if label not in CLASSES:
            raise ValueError('manifestにはdomain=object/humanとauthenticity=real/fakeが必要です。')
        path = (root/row['path']).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path in seen:
            raise ValueError(f'画像パスが不正・欠損・重複しています: {row["path"]}')
        seen.add(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row['sha256']:
            raise ValueError(f'画像ハッシュが一致しません: {path}')
        if digest in hashes:
            raise ValueError(f'同じ画像内容が複数登録されています: {path}')
        hashes.add(digest)
    if limit is not None:
        if limit < 4:
            raise ValueError('--limitは4以上にしてください。')
        selected = []
        for label in CLASSES:
            group = [r for r in rows if r['domain']+'_'+r['authenticity']==label]
            selected.extend(group[:limit//4])
        rows = selected
    return rows

def _scores(model, batch):
    import numpy as np
    values = np.asarray(model.predict_on_batch(batch))
    if values.ndim == 1:
        result = values
    elif values.ndim == 2 and values.shape[1] in (1,2):
        result = values[:,-1]
    else:
        raise ValueError(f'二値分類の出力が必要です: {values.shape}')
    if len(result)!=len(batch) or not np.all(np.isfinite(result)&(result>=0)&(result<=1)):
        raise ValueError('モデル出力が非有限値・確率範囲外、またはbatch数不一致です。')
    return result

def evaluate(data, models, batch_size=16, limit=None, stage2b_crop=None, stage2b_tta="auto"):
    import numpy as np
    from FinalChecker import load_keras_model, load_rgb
    from ModelChecker import FACE_METHODS, inference_settings, prepare_input
    from EvalChecker import resolve_stage2b_tta

    items = load_manifest(data,limit)
    if batch_size < 1:
        raise ValueError('batchは1以上が必要です。')
    loaded, settings = {}, {}
    for stage in ('1','2-A','2-B'):
        path = models[stage]
        print(f'Stage {stage}: {path.name}',flush=True)
        loaded[stage] = load_keras_model(path)
        settings[stage] = inference_settings(stage,path,loaded[stage])
    if set(settings['1'].class_names)!={'object','human'}:
        raise ValueError('Stage1のクラス順にはobject/humanを指定してください。')
    for stage in ('2-A','2-B'):
        if set(settings[stage].class_names)!={'real','fake'}:
            raise ValueError(f'Stage {stage}のクラス順にはreal/fakeを指定してください。')
    use_tta = resolve_stage2b_tta(dict(id='2-B',model=models['2-B']), None, stage2b_tta)
    rows = []
    for start in range(0,len(items),batch_size):
        chunk = items[start:start+batch_size]
        paths = [data/r['path'] for r in chunk]
        rgbs = [load_rgb(p,apply_exif=True) for p in paths]
        x = np.concatenate([prepare_input(p,rgb,settings['1'],False)[1] for p,rgb in zip(paths,rgbs)])
        raw1 = _scores(loaded['1'],x)
        domains = [settings['1'].class_names[int(s>=settings['1'].threshold)] for s in raw1]
        branches = {}
        for domain,stage in [('object','2-A'),('human','2-B')]:
            indices = [i for i,d in enumerate(domains) if d==domain]
            if not indices:
                continue
            crop = False
            if stage=='2-B':
                crop = settings[stage].method in FACE_METHODS if stage2b_crop is None else stage2b_crop
            xb = np.concatenate([prepare_input(paths[i],rgbs[i],settings[stage],crop)[1] for i in indices])
            branch_scores = _scores(loaded[stage],xb).astype('float64')
            if stage=='2-B' and use_tta:
                branch_scores = .5*(branch_scores + _scores(loaded[stage],xb[:,:,::-1,:]).astype('float64'))
            for i,score in zip(indices,branch_scores):
                branches[i]=(stage,float(score))
        for i,item in enumerate(chunk):
            stage,score = branches[i]
            domain,auth = classify(float(domains[i]=='human'),score,settings[stage].class_names,
                                   branch_threshold=settings[stage].threshold)
            real_score = score if settings[stage].class_names[1]=='real' else 1-score
            human_score = float(raw1[i]) if settings['1'].class_names[1]=='human' else 1-float(raw1[i])
            rows.append(dict(file=item['path'],true_domain=item['domain'],true_auth=item['authenticity'],
                             pred_domain=domain,pred_auth=auth,stage2_branch=stage,
                             prob_human=human_score,stage1_raw=float(raw1[i]),
                             stage2_raw=score,prob_real=real_score,image_sha256=item['sha256'],
                             source_id=item.get('source_id','')))
        print(f'通し推論: {min(start+batch_size,len(items))}/{len(items)}',flush=True)
    return dict(metrics=summarize(rows),rows=rows,models={k:str(v) for k,v in models.items()},
                data=str(data),smoke_test=limit is not None,
                manifest_sha256=file_sha256(data/'manifest.csv'),
                models_sha256={k:file_sha256(v) for k,v in models.items()},
                created_at=datetime.datetime.now().astimezone().isoformat(),
                preprocessing={k:dict(method=v.method,size=v.size,class_names=list(v.class_names),
                                      scale=v.scale,threshold=v.threshold) for k,v in settings.items()},
                stage2b_crop=stage2b_crop,stage2b_tta=use_tta)

def print_summary(report):
    m=report['metrics']
    print('\n通し評価: '+('少数QA（本評価ではありません）' if report['smoke_test'] else '最終4分類'))
    print(f'全体: {m["accuracy"]:.2%} ({m["correct"]}/{m["n"]})')
    print(f'Stage1の振り分け: {m["stage1_accuracy"]:.2%} ({m["stage1_correct"]}/{m["n"]})')
    print('Stage2-B左右反転TTA:', '有効' if report['stage2b_tta'] else 'なし')
    for name,item in m['groups'].items():
        accuracy='—' if item['accuracy'] is None else f'{item["accuracy"]:.2%}'
        print(f'  {name}: {accuracy} ({item["correct"]}/{item["n"]})')
    print('Stage2（正しく分岐した画像のみ。全体精度とは別指標）')
    for name,item in m['conditional_stage2'].items():
        accuracy='—' if item['accuracy'] is None else f'{item["accuracy"]:.2%}'
        print(f'  {name}: {accuracy} ({item["correct"]}/{item["n"]})')
    print('混同行列（行=正解、列=予測）:',', '.join(CLASSES))
    for name,line in zip(CLASSES,m['confusion_matrix']):print(name,line)

def show_gui(report):
    import tkinter as tk
    from tkinter import ttk
    m=report['metrics'];root=tk.Tk();root.title('階層型モデル 通し評価');root.geometry('780x580')
    tk.Label(root,text='Stage1 → Stage2-A / Stage2-B 通し評価',font=('Meiryo',17,'bold')).pack(pady=12)
    text=f'最終4分類: {m["accuracy"]:.2%}  ({m["correct"]}/{m["n"]}枚)'
    tk.Label(root,text=text,font=('Meiryo',14,'bold')).pack()
    tk.Label(root,text=f'Stage1の振り分け: {m["stage1_accuracy"]:.2%}',font=('Meiryo',11)).pack(pady=5)
    tk.Label(root,text='Stage2-B左右反転TTA: '+('有効' if report.get('stage2b_tta') else 'なし')).pack()
    if report['smoke_test']:tk.Label(root,text='少数QAの結果です。本評価ではありません。',fg='#a34a00').pack()
    labels={'object_real':'物体・実写','object_fake':'物体・AI生成','human_real':'人物・実写','human_fake':'人物・AI生成'}
    table=ttk.Treeview(root,columns=('group','correct','n','accuracy'),show='headings',height=4)
    for key,label in [('group','正解区分'),('correct','的中数'),('n','枚数'),('accuracy','最終正答率')]:
        table.heading(key,text=label);table.column(key,width=160,anchor='center')
    for name,item in m['groups'].items():
        table.insert('',tk.END,values=(labels[name],item['correct'],item['n'],
                                      '—' if item['accuracy'] is None else f'{item["accuracy"]:.2%}'))
    table.pack(padx=15,pady=10,fill='x')
    tk.Label(root,text='混同行列：行＝正解、列＝予測（Stage1の誤分岐も不正解）').pack()
    frame=tk.Frame(root);frame.pack(pady=6)
    for col,name in enumerate(CLASSES,1):tk.Label(frame,text=labels[name],width=14).grid(row=0,column=col)
    for row,(name,line) in enumerate(zip(CLASSES,m['confusion_matrix']),1):
        tk.Label(frame,text=labels[name],width=14).grid(row=row,column=0)
        for col,value in enumerate(line,1):
            tk.Label(frame,text=str(value),width=14,relief='groove',bg='#e8f3e8' if row==col else '#f8eeee').grid(row=row,column=col)
    tk.Label(root,text='使用モデル: '+' / '.join(Path(v).name for v in report['models'].values()),wraplength=740).pack(pady=6)
    tk.Button(root,text='閉じる',command=root.destroy,width=15).pack(pady=8)
    root.mainloop()

def main(argv=None):
    from FinalChecker import DEFAULT_MODELS
    from ModelSelection import add_model_arguments,choose_models
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=DEFAULT_DATA)
    parser.add_argument('--batch',type=int,default=16)
    parser.add_argument('--limit',type=int,help='少数QA用。4区分から同数抽出します')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--csv',type=Path)
    parser.add_argument('--no-gui',action='store_true')
    parser.add_argument('--stage2b-crop',choices=('on','off','aligned','wide'))
    parser.add_argument('--stage2b-tta',choices=('auto','on','off'),default='auto')
    add_model_arguments(parser)
    args=parser.parse_args(argv)
    try:
        load_manifest(args.data,args.limit)
        models=choose_models(parser,args,DEFAULT_MODELS)
        if models is None:return
        crop={'on':True,'off':False}.get(args.stage2b_crop,args.stage2b_crop)
        report=evaluate(args.data,models,args.batch,args.limit,crop,args.stage2b_tta)
    except (ValueError,OSError) as exc:parser.error(str(exc))
    output=args.out or PROJECT/'runs'/('Pipeline_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True,exist_ok=False)
    (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    if args.csv:
        args.csv.parent.mkdir(exist_ok=True,parents=True)
        with args.csv.open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(report['rows'][0]));writer.writeheader();writer.writerows(report['rows'])
    print_summary(report);print('保存先:',output)
    if not args.no_gui:show_gui(report)
    return report

if __name__=='__main__':main()
