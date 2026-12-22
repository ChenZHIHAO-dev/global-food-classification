from pathlib import Path
import json, numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round9_hetero'; CACHE=OUT/'cache'; SEED=42
# load labels and cached features
import csv,io
from zipfile import ZipFile
zip_path=Path('/Users/czh/Downloads/全球特色美食图像分类.zip')
with ZipFile(zip_path) as z:
 tr=list(csv.DictReader(io.TextIOWrapper(z.open('train.csv'),encoding='utf-8-sig')))
 te=list(csv.DictReader(io.TextIOWrapper(z.open('test.csv'),encoding='utf-8-sig')))
ids=np.array([r['id'] for r in tr]); yname=np.array([r['label'] for r in tr]); classes=np.unique(yname); y=np.searchsorted(classes,yname); tid=np.array([r['id'] for r in te])
with np.load(ROOT/'outputs/round5/finetune_comparison.npz') as d:
 assert np.array_equal(d['ids'],ids); assert np.array_equal(d['test_ids'],tid)
 anchor_oof=d['all_three_oof']; anchor_test=d['all_three_test']
# existing Round8 global_local_svm OOF (if available)
with np.load(ROOT/'outputs/round8/scores.npz') as d:
    if 'ids' in d.files:
        assert np.array_equal(d['ids'], ids)
    if 'test_ids' in d.files:
        assert np.array_equal(d['test_ids'], tid)
    if 'classes' in d.files:
        assert np.array_equal(d['classes'], classes)
    r8_oof=d['global_local_svm_oof']; r8_test=d['global_local_svm_test']

splits = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(ids, y))
fold_index = np.empty(len(y), dtype=np.int32)
for fold, (_, validation_indices) in enumerate(splits):
    fold_index[validation_indices] = fold

def eval_feature(name):
 with np.load(CACHE/f'{name}_train_4view.npz') as a, np.load(CACHE/f'{name}_test_4view.npz') as b:
  assert np.array_equal(a['ids'], ids), f'{name}: train ID mismatch'
  assert np.array_equal(b['ids'], tid), f'{name}: test ID mismatch'
  x=a['features'].astype('float32'); xt=b['features'].astype('float32')
  assert x.shape[0] == len(y) and xt.shape[0] == len(tid)
  assert x.shape[1] == xt.shape[1]
  assert np.isfinite(x).all() and np.isfinite(xt).all()
 o=np.zeros((len(y),len(classes))); q=np.zeros((len(xt),len(classes))); count=np.zeros(len(y))
 for fold,(tridx,va) in enumerate(splits):
  model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500,random_state=SEED))
  model.fit(x[tridx],y[tridx]);o[va]=model.predict_proba(x[va]);q+=model.predict_proba(xt)/5
 return o,q
results={}; probs={"anchor":(anchor_oof,anchor_test),"round8_global_local_svm":(r8_oof,r8_test)}
for name in ['dino','convnext','siglip','naflex_siglip']:
 o,q=eval_feature(name); probs[name]=(o,q)
for name,(o,q) in probs.items():
 pred=o.argmax(1);results[name]={'micro':float(accuracy_score(y,pred)),'balanced':float(balanced_accuracy_score(y,pred))}
# prior calibration tests on each family and anchor
prior=np.bincount(y,minlength=len(classes))/len(y)
def adj(p,tau):
 z=np.log(np.clip(p,1e-8,1))-tau*np.log(prior)[None,:]; z-=z.max(1,keepdims=True); z=np.exp(z); return z/z.sum(1,keepdims=True)
for name,(o,q) in list(probs.items()):
 for tau in [0,.25,.5,.75,1]:
  p=adj(o,tau).argmax(1);results[f'{name}_tau{tau}']={'micro':float(accuracy_score(y,p)),'balanced':float(balanced_accuracy_score(y,p))}
# greedy convex blend candidates with anchor. Keep only if both metrics > anchor.
anchor_metrics=results['anchor'];
for name in ['dino','convnext','siglip','naflex_siglip','round8_global_local_svm']:
 best=None
 for w in np.arange(0,1.01,.05):
  p=(1-w)*anchor_oof+w*probs[name][0]
  pred=p.argmax(1); rec={'w':float(w),'micro':float(accuracy_score(y,pred)),'balanced':float(balanced_accuracy_score(y,pred))}
  if best is None or (rec['micro'],rec['balanced'])>(best['micro'],best['balanced']):best=rec
  if rec['micro']>anchor_metrics['micro'] and rec['balanced']>anchor_metrics['balanced']:
   results[f'blend_anchor_{name}']=rec
 if best: results[f'best_blend_any_{name}']=best
# multi-family grid around anchor, only modest weights
best=None
for wd in np.arange(0,0.51,.05):
 for wc in np.arange(0,0.51-wd,.05):
  for ws in np.arange(0,0.51-wd-wc,.05):
   for wn in np.arange(0,0.51-wd-wc-ws,.05):
    wa=1-wd-wc-ws-wn
    p=wa*anchor_oof+wd*probs['dino'][0]+wc*probs['convnext'][0]+ws*probs['siglip'][0]+wn*probs['naflex_siglip'][0]
    pred=p.argmax(1); rec={'weights':{'anchor':float(wa),'dino':float(wd),'convnext':float(wc),'siglip':float(ws),'naflex_siglip':float(wn)},'micro':float(accuracy_score(y,pred)),'balanced':float(balanced_accuracy_score(y,pred))}
    if best is None or (rec['micro'],rec['balanced'])>(best['micro'],best['balanced']):best=rec
    if rec['micro']>anchor_metrics['micro'] and rec['balanced']>anchor_metrics['balanced']:
     results['blend_anchor_multi'] = rec
results['best_anchor_multi']=best
np.savez_compressed(OUT/'reports/anchor_greedy_probabilities.npz', ids=ids, test_ids=tid, y=y, classes=classes, fold_index=fold_index, **{f'oof_{k}':v[0] for k,v in probs.items()}, **{f'test_{k}':v[1] for k,v in probs.items()})
report={'anchor':anchor_metrics,'results':results,'classes':classes.tolist(),'n_train':len(y),'folds':'StratifiedKFold(5,shuffle=True,random_state=42)','anchor_source':'outputs/round5/finetune_comparison.npz all_three_oof', 'selection_scope': 'Exploratory weight and tau search evaluated on the same OOF labels. No nested selection claim.', 'fold_validation_sizes': [len(validation) for _, validation in splits]}
(OUT/'reports/anchor_greedy.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
print(json.dumps(report,indent=2,ensure_ascii=False))
