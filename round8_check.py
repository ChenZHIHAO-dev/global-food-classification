"""Hold out whole, approximately balanced batches before training. No leaderboard inputs."""
from round8_evaluate import OUT, kernels, balanced, fit, SEED, StratifiedKFold, kr_scores
from scipy.special import softmax
import numpy as np
import json, csv, io, hashlib, argparse
from zipfile import ZipFile
from pathlib import Path

def read(z,name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig'))))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-zip',type=Path,required=True)
    args=parser.parse_args()
    with np.load(OUT/'scores.npz') as d:
        ids,tid,cl,labels=[d[k] for k in ('ids','test_ids','classes','y')]
        candidate=cl[balanced(d['global_local_ridge_test'])]
        np.testing.assert_array_equal(candidate,cl[balanced(d['blend_ridge_test'])])
        previous=[cl[balanced(d[k+'_test'])] for k in ('round5','round7')]
    with ZipFile(args.data_zip) as z:
        template=read(z,'submission_example.csv')
        rows=read(z,'train.csv')
        np.testing.assert_array_equal([r['id'] for r in rows],ids)
        np.testing.assert_array_equal([r['label'] for r in rows],labels)
        np.testing.assert_array_equal([r['id'] for r in read(z,'test.csv')],tid)
    y=np.searchsorted(cl,labels)
    k=kernels(ids,tid)['global_local']
    test=np.arange(len(ids),len(k))
    groups=[np.flatnonzero(y==j) for j in range(10)]
    trials=[]
    # Refit from scratch for each held-out batch. Compare the two classifier types
    # with the same frozen kernel, using fresh, repeated train/validation partitions.
    rng=np.random.default_rng(SEED+123)
    for i in range(50):
        sizes=rng.permutation([16]*8+[15]*2)
        valid=rng.permutation(np.concatenate([rng.choice(g,n,replace=False) for g,n in zip(groups,sizes)]))
        tr=np.setdiff1d(np.arange(len(y)),valid)
        assert len(tr)==754 and len(valid)==158
        results=[]
        for kind in ['svm','ridge']:
            p,params=fit(k,y,tr,valid,kind)
            results.extend([int(np.sum(a==y[valid])) for a in (p.argmax(1),balanced(p))])
        reg,scale=params
        bag=np.mean([softmax(kr_scores(k,y,tr[a],valid,reg)*scale,axis=1)
                    for a,_ in StratifiedKFold(5,shuffle=True,random_state=SEED+i).split(tr,y[tr])],axis=0)
        results.extend([int(np.sum(a==y[valid])) for a in (bag.argmax(1),balanced(bag))])
        trials.append(results)
    arr=np.array(trials)
    diff=arr[:,3]-arr[:,1]
    result=dict(held_out_n=158, repeats=len(trials), mean_correct=dict(zip(
        ['svm','svm_uniform','ridge','ridge_uniform','bagged','bagged_uniform'],arr.mean(0).tolist())),
        win_tie_loss=[int(np.sum(op(diff,0))) for op in (np.greater,np.equal,np.less)])
    result['bagged_vs_svm_uniform']=[int(np.sum(op(arr[:,5]-arr[:,1],0))) for op in
                                  (np.greater,np.equal,np.less)]
    print('Holdout',result,flush=True)
    parts=[]
    _,(reg,scale)=fit(k,y,np.arange(len(ids)),test,'ridge')
    fixed=[]
    for seed in range(SEED,SEED+10):
        for tr,_ in StratifiedKFold(5,shuffle=True,random_state=seed).split(ids,labels):
            probs,_=fit(k,y,tr,test,'ridge')
            parts.append(probs)
            fixed.append(softmax(kr_scores(k,y,tr,test,reg)*scale,axis=1))
    new=np.stack([cl[balanced(p)] for p in parts])
    delta=(candidate!=previous[0]) | (candidate!=previous[1])
    result['same_as_full_of_50']=int(np.sum(np.all(new==candidate,axis=1)))
    result['support']=[dict(id=str(tid[i]),class_name=str(candidate[i]),votes=int(sum(new[:,i]==candidate[i])))
                       for i in np.flatnonzero(delta)]
    result['matches_mean_of_50']=bool(np.array_equal(candidate,cl[balanced(np.mean(parts,axis=0))]))
    result['distances_to_prior']=[int(np.sum(candidate!=p)) for p in previous]
    for tag, pool in [('fixed',fixed),('retuned',parts)]:
        avg = cl[balanced(np.mean(pool,axis=0))]
        by_seed = np.stack([cl[balanced(np.mean(pool[i:i+5],axis=0))] for i in range(0,50,5)])
        result[tag] = dict(distances_to_prior=[int(np.sum(avg!=p)) for p in previous],
                           matches_out_of_10=int(np.all(by_seed==avg,axis=1).sum()),
                           same_as_full=bool(np.array_equal(avg,candidate)))
    table=dict(zip(tid,candidate))
    assert len(template)==len(table)==len(set(row['id'] for row in template))==608
    path=OUT/'submission_global_local_ridge.csv'
    with path.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','label'])
        w.writerows((row['id'],table[row['id']]) for row in template)
    with path.open(newline='') as f:
        reader=csv.DictReader(f)
        assert reader.fieldnames==['id','label']
        assert list(reader)==[dict(id=r['id'],label=table[r['id']]) for r in template]
    assert set(candidate)==set(labels)
    result['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT/'holdout.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)

if __name__=='__main__':
    main()
