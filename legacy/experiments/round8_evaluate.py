"""Compare local patch distributions and global features on identical folds."""
import json
import csv
import numpy as np
from scipy.linalg import solve
from scipy.special import softmax, log_softmax
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from round8_features import R5, OUT, ROOT, unit
from round5_compare import balanced

SEED = 42
TRIO = ['tacos','falafel','shawarma']


def kernels(train_ids,test_ids):
    mats = {}
    key = json.loads((R5/'metrics.json').read_text())['feature_key']
    xs=[]
    for split, names in [('train',train_ids),('test',test_ids)]:
        with np.load(OUT/f'local_{split}.npz') as f:
            np.testing.assert_array_equal(f['ids'],names)
            fields={name:f[name] for name in f.files if name!='ids'}
        with np.load(R5/f'features_{split}_{key}.npz') as f:
            np.testing.assert_array_equal(f['ids'],names)
            fields['global']=unit(unit(f['pooled']).mean(1))
        xs.append(fields)
    for k in xs[0]:
        x=np.vstack([v[k] for v in xs])
        mats[k]=(x@x[:len(train_ids)].T).astype(np.float64)
    texture=(mats['penultimate_cov']+mats['final_tokens_cov']+
             mats['penultimate_std']+mats['final_tokens_std'])/4
    patch=(mats['penultimate_mean']+mats['final_tokens_mean'])/2
    return {'global':mats['global'], 'texture':texture,
            'local':(texture+patch)/2, 'global_local':.5*mats['global']+.25*(texture+patch)}


def kr_scores(k,y,ref,query,reg):
    a=k[np.ix_(ref,ref)]
    b=k[np.ix_(query,ref)]
    mu=a.mean(0)
    a=a-mu[None,:]-mu[:,None]+mu.mean()
    b=b-mu[None,:]-b.mean(1)[:,None]+mu.mean()
    a.flat[::len(a)+1]+=reg
    targets=np.eye(10)[y[ref]]
    intercept=targets.mean(0)
    return b@solve(a,targets-intercept,assume_a='pos',check_finite=False)+intercept


def fit(k,y,ref,query,method):
    if method=='svm':
        model=SVC(C=1.,probability=True,kernel='precomputed',random_state=SEED)
        model.fit(k[np.ix_(ref,ref)],y[ref])
        return model.predict_proba(k[np.ix_(query,ref)]),None
    folds=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED)
    splits=list(folds.split(ref,y[ref]))
    options=[]
    for reg in [.01,.1,1.,10.]:
        inner=np.empty((len(ref),10))
        for tr,va in splits:
            inner[va]=kr_scores(k,y,ref[tr],ref[va],reg)
        correct=(inner.argmax(1)==y[ref]).sum()
        for scale in [5,10,20,40,80]:
            nll=-log_softmax(inner*scale,axis=1)[np.arange(len(ref)),y[ref]].mean()
            options.append((-int(correct),float(nll),reg,scale))
    _,_,reg,scale=min(options)
    return softmax(kr_scores(k,y,ref,query,reg)*scale,axis=1),[reg,scale]

def validation(k,y,method,splits):
    p=np.zeros((len(y),10))
    configs=[]
    for a,b in splits:
        p[b],param=fit(k,y,a,b,method)
        configs.append(param)
    q,final=fit(k,y,np.arange(len(y)),np.arange(len(y),len(k)),method)
    return p,q,configs+[final]


def simulate(pred,y,samples):
    return np.array([np.sum(balanced(pred[idx])==y[idx]) for idx in samples])


def batches(y):
    rng=np.random.default_rng(SEED)
    groups=[np.flatnonzero(y==k) for k in range(10)]
    for _ in range(300):
        counts=rng.permutation([61]*8+[60]*2)
        yield rng.permutation(np.concatenate([rng.choice(g,n,replace=False) for g,n in zip(groups,counts)]))


def main():
    with np.load(R5/'finetune_probabilities.npz') as d:
        ids,test_ids,cl,labels=[d[k] for k in ('ids','test_ids','classes','y')]
    y=np.searchsorted(cl,labels)
    with np.load(R5/'finetune_comparison.npz') as d:
        np.testing.assert_array_equal(d['ids'],ids)
        np.testing.assert_array_equal(d['test_ids'],test_ids)
        np.testing.assert_array_equal(d['classes'],cl)
        baseline=(d['all_three_oof'],d['all_three_test'])
        recent=(d['finetuned_neighbors_oof'],d['finetuned_neighbors_test'])
    splits=list(StratifiedKFold(5,shuffle=True,random_state=SEED).split(ids,y))
    scores={'round5':baseline,'round7':recent}
    params={}
    kernels_by_name=kernels(ids,test_ids)
    for name,k in kernels_by_name.items():
        for method in ['svm','ridge']:
            tag=name+'_'+method
            p,q,params[tag]=validation(k,y,method,splits)
            scores[tag]=(p,q)
            if name=='global_local':
                scores['blend_'+method]=tuple((l+r)/2 for l,r in zip(baseline,(p,q)))
    base=baseline[0].argmax(1)
    focus=np.isin(labels,TRIO)
    report={}
    for tag,(p,q) in scores.items():
        np.testing.assert_allclose(p.sum(1),1,atol=1e-5)
        np.testing.assert_allclose(q.sum(1),1,atol=1e-5)
        pred=p.argmax(1)
        report[tag]=dict(correct=int((pred==y).sum()),trio_correct=int((pred[focus]==y[focus]).sum()),
            fixed=int(((base!=y)&(pred==y)).sum()),broken=int(((base==y)&(pred!=y)).sum()),
            nll=float(-np.log(p[np.arange(len(y)),y].clip(1e-10)).mean()),
            folds=[int((pred[b]==y[b]).sum()) for _,b in splits])
        print(tag,report[tag],flush=True)
    # Test-file comparisons only after computing validation results.
    refs=[]
    for folder,filename,k in [(R5,'submission_so400m_uniform_assumption.csv','round5'),
            (ROOT/'round7','submission_so400m_knn_uniform.csv','round7')]:
        with (folder/filename).open() as f:
            table={r['id']:r['label'] for r in csv.DictReader(f)}
        pred=cl[balanced(scores[k][1])]
        np.testing.assert_array_equal(pred,[table[i] for i in test_ids])
        refs.append(pred)
    sims={}
    sample=list(batches(y))
    for tag,(p,q) in scores.items():
        r=report[tag]
        r['test_changes']={name:[int(sum(variant!=ref)) for ref in refs]
                      for name,variant in [('direct',cl[q.argmax(1)]),('uniform',cl[balanced(q)])]}
        if tag in ['round5','round7','global_local_ridge','blend_ridge','blend_svm'] or r['correct']>=report['round5']['correct']:
            sims[tag]=simulate(p,y,sample)
            r['avg_correct_uniform_608']=float(sims[tag].mean())
            r['paired_win_tie_loss']=[int(sum(fn(sims[tag],sims['round5']))) for fn in (np.greater,np.equal,np.less)]
            print(tag,r['avg_correct_uniform_608'],r['paired_win_tie_loss'],r['test_changes'],flush=True)
    np.savez_compressed(OUT/'scores.npz',ids=ids,test_ids=test_ids,classes=cl,y=labels,
        **{tag+'_'+suffix:val for tag,pair in scores.items() for suffix,val in zip(['oof','test'],pair)})
    (OUT/'validation.json').write_text(json.dumps(dict(trio_size=int(focus.sum()),models=report,parameters=params),indent=2))
if __name__=='__main__':
    main()
