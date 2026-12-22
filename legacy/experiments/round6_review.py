"""Cross-encoder diagnostics. IDs only align features and select the row to report."""
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.svm import SVC
from round5_compare import balanced, sensitivity

ROOT = Path(__file__).resolve().parents[2] / 'outputs'
OUT = ROOT / 'round6'
R5 = ROOT / 'round5'
GROUP = np.array(['falafel','shawarma','tacos'])
SEED = 42

def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def unit(x):
    return x / np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)

def features(split, names, include_crops):
    def load(pattern, field):
        path = ROOT / pattern.format(s=split)
        with np.load(path) as d:
            ids=d['ids']
            index={item:i for i,item in enumerate(ids)}
            assert len(index)==len(ids)
            x=d[field][[index[item] for item in names]]
            return unit(x.mean(1) if x.ndim==3 else x)
    main='optimization/features/'
    so='round5/features_{s}_2d85ed7e8e7efefa.npz'
    def dual(path,field='patch'):
        return unit(np.hstack([load(path,'pooled'),load(path,field)]))
    result = {
        'SO400M': dual(so),
        'SigLIP384': dual('round4/siglip384_{s}_be9daf580d474107.npz'),
        'CLIP336':unit(2*load(main+'clip_{s}_546dd895855f982a.npz','image')+
                       load('round3/features/clip_large_extra_{s}_fb1a6e2e4d664929.npz','image')),
        'DINOv2':unit(np.hstack([unit(np.mean([load(main+'dino_{s}_'+view+'_e71d450afd3a82cb.npz',field)
                        for view in ['224_pad_flip0','224_stretch_flip1','336_pad_flip0']],axis=0))
                        for field in ['cls','patch']])),
        'ConvNeXt':dual('round4/convnext_{s}_cd252fc67e8d3e1d.npz','local'),
    }
    if include_crops:
        result['CLIP_crops']=load('round6/crops_{s}.npz','features')
    return result

def specialist(train, test, labels, splits):
    """Class-balanced linear SVM. Platt scaling uses training data within each fit."""
    gram = np.asarray(train@train.T,dtype=np.float64)
    query = np.asarray(test@train.T,dtype=np.float64)
    def fit(a):
        return SVC(C=1.,kernel='precomputed',class_weight='balanced',probability=True,
                   random_state=SEED).fit(gram[np.ix_(a,a)],labels[a])
    oof=np.zeros((len(labels),len(np.unique(labels))))
    reps=np.zeros(len(labels))
    parts=[]
    for a,b in splits:
        model=fit(a)
        oof[b]+=model.predict_proba(gram[np.ix_(b,a)])
        reps[b]+=1
        parts.append(model.predict_proba(query[:,a]))
    assert reps.min()>=1
    return oof/reps[:,None],fit(np.arange(len(labels))).predict_proba(query),np.stack(parts)

def mean_models(results):
    # Equal weight to each encoder family, including when multiple views are used.
    families=[['SO400M','SigLIP384'],['CLIP336','CLIP_crops'],['ConvNeXt'],['DINOv2']]
    return tuple(np.mean([np.mean([results[key][i] for key in group if key in results],axis=0)
                    for group in families],axis=0) for i in range(3))

def main():
    with np.load(R5/'finetune_probabilities.npz') as d:
        ids,tid,y,cl,folds,full=[d[k] for k in ('ids','test_ids','y','classes','folds','full')]
    with np.load(R5/'finetune_comparison.npz') as d:
        np.testing.assert_array_equal(ids,d['ids'])
        np.testing.assert_array_equal(tid,d['test_ids'])
        np.testing.assert_array_equal(cl,d['classes'])
        p,q=d['all_three_oof'],d['all_three_test']
        components={name:d[name+'_test'] for name in ('svm','neighbors','finetuned','all_three')}
    review=read(R5/'finetune_review.csv')
    target,=[r['id'] for r in review if r['round3']!=r['uniform_assumption'] and r['uniform_fold_support']=='2']
    j=np.flatnonzero(tid==target).item()
    incumbent={r['id']:r['label'] for r in read(ROOT/'round3/submission_round3.csv')}
    base=np.array([incumbent[item] for item in tid])
    initial=cl[balanced(q)]
    prior={r['id']:r['uniform_assumption'] for r in review}
    np.testing.assert_array_equal(initial,[prior[item] for item in tid])
    columns=np.searchsorted(cl,GROUP)
    tr=np.flatnonzero(np.isin(y,GROUP))
    te=np.flatnonzero(np.isin(cl[q.argmax(1)],GROUP))
    local_idx=np.flatnonzero(te==j).item()
    crops=(OUT/'crops_test.npz').exists()
    if not crops:
        raise FileNotFoundError('Run round6_crops.py before round6_review.py')
    train=features('train',ids[tr],crops)
    test=features('test',tid[te],crops)
    active=y[tr]!='tacos'
    yt=y[tr][active]
    splits=list(RepeatedStratifiedKFold(n_splits=5,n_repeats=10,random_state=SEED).split(yt,yt))
    binary={k:specialist(train[k][active],test[k],yt,splits) for k in train}
    binary['average']=mean_models(binary)
    report={'target':target,'conditional_classes':GROUP.tolist(),
            'target_scores':{k:v[j,columns].tolist() for k,v in components.items()},
            'fold_raw':folds[:,j][:,columns].tolist(),'full_raw':full[j,columns].tolist(),
            'binary_n':len(yt),'binary':{},'three_class':{}}
    for name,(oof,prob,votes) in binary.items():
        pred=GROUP[oof.argmax(1)]
        record={'correct':int(sum(pred==yt)), 'falafel_score':float(prob[local_idx,0]),
                'shawarma_votes_of_50':int(sum(votes[:,local_idx,1]>.5))}
        report['binary'][name]=record
        print('Binary',name,record)
    # Recompute the globally best feasible assignment excluding the original choice for the diagnostic row.
    # This counterfactual never goes to a submission file.
    alt=q.copy()
    alt[j,np.searchsorted(cl,initial[j])]=0
    other=cl[balanced(alt)]
    diff=np.flatnonzero(initial!=other)
    def ll(a):
        return np.log(q[np.arange(len(q)),np.searchsorted(cl,a)].clip(1e-12)).sum()
    report['conditional_alternative']={'log_score_gap':float(ll(initial)-ll(other)),
          'changes':[(str(tid[i]),str(initial[i]),str(other[i])) for i in diff]}
    print(report['conditional_alternative'])
    outer=list(StratifiedKFold(5,shuffle=True,random_state=SEED).split(ids,y))
    splits3=[(np.flatnonzero(np.isin(tr,a)),np.flatnonzero(np.isin(tr,b))) for a,b in outer]
    results={k:specialist(train[k],test[k],y[tr],splits3) for k in train}
    results['average']=mean_models(results)
    for k,(oof,prob,_) in results.items():
        detail=dict(correct=int((GROUP[oof.argmax(1)]==y[tr]).sum()),n=len(tr),
                    target=prob[local_idx].tolist(),alt_images={str(tid[i]):prob[np.flatnonzero(te==i).item()].tolist() for i in diff})
        print('Three-class',k,detail)
        report['three_class'][k]=detail
    # Resolve competition within the trio only if both leading labels are in it.
    # Preserve all seven unrelated scores and the total mass of the trio.
    def blend(s,idx,prob,weight=.5):
        gate=np.all(np.isin(cl[s.argsort(1)[:,-2:]],GROUP),axis=1)
        assert not np.any(gate & ~np.isin(np.arange(len(s)),idx))
        keep=gate[idx]
        s=s.copy()
        rows=idx[keep]
        vals=s[np.ix_(rows,columns)]
        s[np.ix_(rows,columns)]=(1-weight)*vals + weight*prob[keep]*vals.sum(1,keepdims=True)
        np.testing.assert_allclose(s.sum(1),1,atol=1e-5)
        return s
    oof,prob,by_fold=results["average"]
    r,u=blend(p,tr,oof),blend(q,te,prob)
    updated=cl[balanced(u)]
    def varying_expert(w):
        return np.stack([cl[balanced(blend(q,te,v,w))] for v in by_fold])
    support=varying_expert(.5)
    # Hold the stage-1 gate fixed to isolate variability in the fine-tuning term.
    base_gate=np.all(np.isin(cl[q.argsort(1)[:,-2:]],GROUP),axis=1)
    def variant(part,weight):
        scores=q+.4*(part.astype(float)-components['finetuned'])
        keep=base_gate[te]
        rows=te[keep]
        vals=scores[np.ix_(rows,columns)]
        scores[np.ix_(rows,columns)]=(1-weight)*vals+weight*prob[keep]*vals.sum(1,keepdims=True)
        return cl[balanced(scores)]
    reference=cl[p.argmax(1)]
    revised=cl[r.argmax(1)]
    def changed(a,b,w=.5):
        parts=support if w==.5 else varying_expert(w)
        shifted=np.stack([variant(part,w) for part in folds])
        return [dict(id=str(tid[i]),before=str(a[i]),after=str(b[i]),
                     specialist_support=int(sum(parts[:,i]==b[i])),
                     tuned_support=int(sum(shifted[:,i]==b[i]))) for i in np.flatnonzero(a!=b)]
    checks=sensitivity(r,np.searchsorted(cl,y),outer)
    report["blend"]={"oof_correct":int(sum(revised==y)),"fixed":int(sum((reference!=y)&(revised==y))),
            "broken":int(sum((reference==y)&(revised!=y))),
            "sensitivity": checks, "changes_vs_round3":changed(base,updated),
            "changes_vs_uniform":changed(initial,updated),
            "target_unconstrained":u[j,columns].tolist(),
            "weight_sensitivity":{str(w):changed(base,cl[balanced(blend(q,te,prob,w))],w)
                                  for w in (.1,.25,.5,.75)}}
    report['blend']['weight_oof']={str(w):int(np.sum(cl[blend(p,tr,oof,w).argmax(1)]==y))
                                  for w in (0.,.1,.25,.5,.75)}
    print("Blend", report["blend"])
    OUT.mkdir(exist_ok=True)
    if crops and not np.array_equal(updated,initial):
        template=read(ROOT/'round3/submission_round3.csv')
        by_id=dict(zip(tid,updated))
        with (OUT/'submission_specialist_uniform.csv').open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['id','label'])
            writer.writerows((row['id'],by_id[row['id']]) for row in template)
    np.savez_compressed(OUT/'diagnostic.npz',blend_oof=r,blend_test=u,all_ids=ids,all_test_ids=tid,ids=ids[tr],test_ids=tid[te],y=y[tr],
                        **{k+'_tr':r[0] for k,r in results.items()},
                        **{k+'_te':r[1] for k,r in results.items()})
    if crops:
        (OUT/'review.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    main()
