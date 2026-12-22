"""Paired sensitivity tests on overlapping batches drawn from labeled OOF predictions."""
import json
import numpy as np
from round6_review import OUT, R5, SEED, balanced

def main():
    with np.load(R5/'finetune_probabilities.npz') as d:
        classes, ids, y = d['classes'], d['ids'], d['y']
    with np.load(R5/'finetune_comparison.npz') as d:
        np.testing.assert_array_equal(d['ids'],ids)
        original=d['all_three_oof']
    with np.load(OUT/'diagnostic.npz') as d:
        np.testing.assert_array_equal(d['all_ids'],ids)
        updated=d['blend_oof']
    rng=np.random.default_rng(SEED)
    labels=np.searchsorted(classes,y)
    groups=[np.flatnonzero(y==k) for k in classes]
    report={}
    for scenario in ['near_uniform','mild_imbalance']:
        stats=[]
        for _ in range(300):
            counts=rng.permutation([61]*8+[60]*2)
            if scenario=='mild_imbalance':
                # Redistribute two draws without changing the total batch size.
                a,b=rng.choice(len(counts),size=2,replace=False)
                counts[a]-=2
                counts[b]+=2
            subset=rng.permutation(np.concatenate([rng.choice(g,n,replace=False)
                            for g,n in zip(groups,counts)]))
            assert len(subset)==608 and len(set(subset))==608
            row=[]
            for scores in (original,updated,(original+updated)/2):
                batch=scores[subset]
                raw=batch.argmax(1)
                adjusted=balanced(batch)
                row.extend([int(np.sum(pred==labels[subset])) for pred in (raw,adjusted)])
            stats.append(row)
        arr=np.array(stats)
        delta=arr[:,3]-arr[:,1]
        report[scenario]=dict(n_batches=len(stats),mean_correct=dict(zip(
            ['original','original_constrained','review','review_constrained','quarter','quarter_constrained'],arr.mean(0).tolist())),
            review_wins=int(sum(delta>0)),ties=int(sum(delta==0)),original_wins=int(sum(delta<0)))
        print(scenario,report[scenario],flush=True)
    (OUT/'simulation.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    main()
