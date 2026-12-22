"""Second-order pooling of local SO400M descriptors, with no fitted test statistics."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / 'outputs'
R5, OUT = ROOT / 'round5', ROOT / 'round8'


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def descriptors(tokens, proj):
    # Normalize unusually large patch activations before computing statistics.
    idx = np.triu_indices(proj.shape[1])
    bilinear, std, mean = [], [], []
    for i in range(0, len(tokens), 12):
        batch = unit(np.asarray(tokens[i:i+12], dtype=np.float32))
        center = batch.mean(2, keepdims=True)
        mean.append(unit(unit(center[:,:,0]).mean(1)))
        residual = batch-center
        std.append(unit(np.sqrt(np.mean(residual**2, axis=2)).mean(axis=1)))
        small = residual @ proj
        cov = (small.swapaxes(-2,-1) @ small).mean(1)/batch.shape[2]
        flat = cov[:,idx[0],idx[1]]
        bilinear.append(unit(np.sign(flat)*np.sqrt(np.abs(flat))))
    return [np.concatenate(x) for x in (bilinear, std, mean)]


def main():
    OUT.mkdir(exist_ok=True)
    key = json.loads((R5/'metrics.json').read_text())['feature_key']
    proj = np.linalg.qr(np.random.default_rng(42).normal(size=(1152,96)))[0].astype(np.float32)
    with np.load(R5/'finetune_probabilities.npz') as source:
        for split,field in [('train','ids'),('test','test_ids')]:
            ids=source[field]
            with np.load(R5/f'features_{split}_{key}.npz') as f:
                np.testing.assert_array_equal(ids,f['ids'])
            values = {'ids':ids}
            for layer in ['penultimate','final_tokens']:
                tokens = np.load(R5/f'{layer}_{split}_{key}.npy',mmap_mode='r')
                assert tokens.shape==(len(ids),2,256,1152)
                for label,x in zip(['cov','std','mean'],descriptors(tokens,proj)):
                    assert np.isfinite(x).all()
                    values[layer+'_'+label]=x
                print(split,layer,len(ids),flush=True)
            np.savez(OUT/f'local_{split}.npz',**values)

if __name__=='__main__':
    main()
