import json,numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,balanced_accuracy_score
P=Path('outputs/round9_hetero/reports/anchor_greedy_probabilities.npz')
with np.load(P) as d:
 y=d['y']; keys=['anchor','round8_global_local_svm','dino','convnext','siglip']; X=np.concatenate([d[f'oof_{k}'] for k in keys],axis=1)
pred=np.empty_like(y)
for tr,va in StratifiedKFold(5,shuffle=True,random_state=42).split(X,y):
 m=LogisticRegression(C=1,max_iter=1000,random_state=42);m.fit(X[tr],y[tr]);pred[va]=m.predict(X[va])
report={'keys':keys,'micro':float(accuracy_score(y,pred)),'balanced':float(balanced_accuracy_score(y,pred))}
Path('outputs/round9_hetero/reports/nested_meta_audit.json').write_text(json.dumps(report,indent=2));print(report)
