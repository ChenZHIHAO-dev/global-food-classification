"""Compare last-block training, SVM and nearest neighbours on matching folds."""
import csv
import json

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import StratifiedKFold

from optimize_food_svm import calibrated_probabilities, similarities, combine, save_cache
from round5_so400m import OUT, R3, SEED, average_views
from round3_food import write_submission


def read_csv(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def neighbors(sim, labels, k, temperature, n_classes):
    indices = np.argpartition(-sim, k-1, axis=1)[:, :k]
    weights = np.take_along_axis(sim, indices, axis=1)
    weights = np.exp((weights - weights.max(axis=1, keepdims=True))/temperature)
    probs = np.zeros((len(sim), n_classes))
    np.add.at(probs, (np.arange(len(sim))[:, None], labels[indices]), weights)
    return probs / probs.sum(1, keepdims=True)


def nested_neighbors(sim, y, splits):
    train, test = sim
    n_classes = len(np.unique(y))
    def fit(ref, query):
        inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
        folds = [(ref[a], ref[b]) for a,b in inner.split(ref, y[ref])]
        def performance(params):
            correct, log_loss = 0, 0.
            for a, b in folds:
                p = neighbors(train[np.ix_(b, a)], y[a], *params, n_classes)
                correct += (p.argmax(1) == y[b]).sum()
                log_loss -= np.log(p[np.arange(len(b)), y[b]]+1e-9).sum()
            return correct, -log_loss
        params = max([(k,t) for k in (1,3,5,10,20,40) for t in (.025,.05,.1)], key=performance)
        return neighbors(query[:, ref], y[ref], *params, n_classes)
    oof = np.zeros((len(y), n_classes))
    for ref, val in splits:
        oof[val] = fit(ref, train[val])
    return oof, fit(np.arange(len(y)), test)


def balanced(p):
    """Optional assumption: each class has floor(n/c) or ceil(n/c) items.
    Dummy rows can take only extra slots. No per-class targets are supplied.
    """
    n, c = p.shape
    slots = (n+c-1)//c
    labels = np.repeat(np.arange(c), slots)
    cost = np.full((len(labels), len(labels)), np.inf)
    cost[:n] = -np.log(np.clip(p[:, labels], 1e-12, 1))
    cost[n:, slots-1::slots] = 0
    _, cols = linear_sum_assignment(cost)
    result = labels[cols[:n]]
    counts = np.bincount(result, minlength=c)
    assert counts.max()-counts.min() <= 1
    return result


def sensitivity(p, y, splits):
    # The full folds are not balanced. Measure the cost of a wrong assumption
    # and simulate genuinely near-balanced validation batches separately.
    rng = np.random.default_rng(SEED)
    n_classes = p.shape[1]
    full, samples = np.empty_like(y), []
    for _, val in splits:
        full[val] = balanced(p[val])
        groups = [val[y[val] == k] for k in range(n_classes)]
        size = min(map(len, groups))
        for _ in range(40):
            short = rng.choice(n_classes, size=2, replace=False)
            subset = rng.permutation(np.concatenate([
                rng.choice(g, size-int(k in short), replace=False) for k,g in enumerate(groups)
            ]))
            samples.append([(pred == y[subset]).mean() for pred in
                            (p[subset].argmax(1), balanced(p[subset]))])
    scores = np.mean(samples, axis=0)
    return dict(original_folds_forced_uniform_correct=int((full == y).sum()),
                simulated_near_uniform_independent=float(scores[0]),
                simulated_near_uniform_constrained=float(scores[1]))


def main():
    with np.load(OUT / "finetune_probabilities.npz") as data:
        ids, test_ids, y, classes = (data[k] for k in ("ids","test_ids","y","classes"))
        tuned = (data["oof"], data["test"])
        fold_test, full_test = data["folds"], data["full"]
    labels = np.searchsorted(classes, y)
    splits = list(StratifiedKFold(5,shuffle=True,random_state=SEED).split(ids,y))
    prior = read_csv(OUT / "oof_predictions.csv")
    np.testing.assert_array_equal(ids, [r["id"] for r in prior])
    np.testing.assert_array_equal(y, [r["true_label"] for r in prior])
    template = read_csv(R3 / "submission_round3.csv")
    prev = {r["id"]: r["label"] for r in template}
    old = np.array([r["incumbent"] for r in prior])
    old_test = np.array([prev[item] for item in test_ids])
    key = json.loads((OUT/"finetune_metrics.json").read_text())["feature_key"]
    def features(split, names):
        with np.load(OUT/f"features_{split}_{key}.npz") as f:
            np.testing.assert_array_equal(f["ids"], names)
            return average_views(f["pooled"]), average_views(f["patch"])
    tr, tr_patch = features("train", ids)
    te, te_patch = features("test", test_ids)
    pooled = similarities(tr, te)
    sim = combine([pooled, similarities(tr_patch, te_patch)], [.8,.2])
    knn = nested_neighbors(sim, labels, splits)
    svm = calibrated_probabilities("so400m_pooled", pooled, y)
    models = {
        "finetuned":tuned, "svm":svm, "neighbors":knn,
        "finetuned_svm":combine([tuned,svm],[.5,.5]),
        "finetuned_neighbors":combine([tuned,knn],[.7,.3]),
        "all_three":combine([tuned,svm,knn],[.4,.4,.2]),
    }
    results = {}
    for name,(p,q) in models.items():
        tr_pred, te_pred = classes[p.argmax(1)], classes[q.argmax(1)]
        results[name] = dict(correct=int((tr_pred==y).sum()),
                             fixed=int(((old!=y)&(tr_pred==y)).sum()),
                             broken=int(((old==y)&(tr_pred!=y)).sum()),
                             test_changes=int((te_pred!=old_test).sum()))
        print(name, results[name])
    best = max((name for name in models if "finetuned" in name or name=="all_three"),
               key=lambda n: results[n]["correct"])
    p, q = models[best]
    write_submission(OUT/"submission_so400m_cv.csv", template, test_ids, classes[q.argmax(1)])
    check = sensitivity(p, labels, splits)
    constrained = classes[balanced(q)]
    check["test_changes"] = int((constrained!=old_test).sum())
    check["conditional_model"] = best
    # Change only the fine-tuned component, keeping SVM and kNN fixed.
    tuned_weight = {"finetuned":1., "finetuned_svm":.5, "finetuned_neighbors":.7, "all_three":.4}[best]
    variants = np.stack([classes[balanced(q + tuned_weight*(part.astype(float)-tuned[1]))]
                         for part in fold_test])
    support = (variants == constrained).sum(0)
    check["agreement_varying_tuned_fold_on_changes"] = support[constrained!=old_test].tolist()
    print("CV selection", best, "Prior sensitivity",check)
    if check["simulated_near_uniform_constrained"] > check["simulated_near_uniform_independent"]:
        write_submission(OUT/"submission_so400m_uniform_assumption.csv", template, test_ids, constrained)
    tuned_check = sensitivity(tuned[0], labels, splits)
    constrained_tuned = classes[balanced(tuned[1])]
    by_fold = classes[np.stack([balanced(f) for f in fold_test])]
    tuned_check["test_changes"] = int((constrained_tuned!=old_test).sum())
    tuned_check["same_as_cv_constrained"] = bool(np.array_equal(constrained, constrained_tuned))
    tuned_check["fold_agreement_on_changes"] = (by_fold == constrained_tuned).sum(0)[constrained_tuned!=old_test].tolist()
    print("Tuned prior sensitivity", tuned_check)
    if not tuned_check["same_as_cv_constrained"] and tuned_check["simulated_near_uniform_constrained"] > tuned_check["simulated_near_uniform_independent"]:
        write_submission(OUT/"submission_so400m_tuned_uniform.csv", template, test_ids, constrained_tuned)
    entries = []
    for i, item in enumerate(test_ids):
        ranking = np.argsort(-q[i])
        a, b = ranking[:2]
        entries.append(dict(id=item, round3=old_test[i], best=classes[a], runner_up=classes[b],
                            score=float(q[i,a]), runner_up_score=float(q[i,b]),
                            finetuned=classes[tuned[1][i].argmax()],
                            fold_consensus=int((fold_test[:,i].argmax(1)==a).sum()),
                            full=classes[full_test[i].argmax()], uniform_assumption=constrained[i],
                            uniform_fold_support=int(support[i]),
                            tuned_uniform=constrained_tuned[i], tuned_uniform_folds=int((by_fold[:,i]==constrained_tuned[i]).sum())))
    with (OUT/"finetune_review.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=entries[0].keys())
        writer.writeheader()
        writer.writerows(sorted(entries, key=lambda r:r["score"]-r["runner_up_score"]))
    report = dict(round3_correct=int((old==y).sum()), models=results, selected=best,
                  sensitivity=check, finetuned_sensitivity=tuned_check)
    (OUT/"finetune_comparison.json").write_text(json.dumps(report, indent=2))
    save_cache(OUT/"finetune_comparison.npz",ids=ids,test_ids=test_ids,classes=classes,
               **{name+"_"+key:arr for name,pair in models.items() for key,arr in zip(["oof","test"],pair)})


if __name__=="__main__":
    main()
