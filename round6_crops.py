"""Extract five local views for a training-label-based three-food diagnostic."""
from pathlib import Path
from zipfile import ZipFile
import argparse
import hashlib
import time
import clip
import torch
import numpy as np
from optimize_food_svm import get_image, save_cache, CLIP_LARGE_SHA256
from train_dinov2_svm import ROOT, choose_device, read_csv

def crops(image):
    w,h = image.size
    for x,y,scale in [(0,0,.74),(1,0,.74),(0,1,.74),(1,1,.74),(.5,.5,.56)]:
        size = round(min(w,h)*scale)
        left,top = round(x*(w-size)),round(y*(h-size))
        yield image.crop((left,top,left+size,top+size))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-zip',type=Path,required=True)
    parser.add_argument('--device',default='auto')
    args=parser.parse_args()
    device=choose_device(args.device)
    out=ROOT/'outputs'/'round6'
    out.mkdir(exist_ok=True)
    last=out.parent/'round5'
    with np.load(last/'finetune_probabilities.npz') as d:
        ids,test_ids,classes,y=[d[k] for k in ['ids','test_ids','classes','y']]
    with np.load(last/'finetune_comparison.npz') as d:
        np.testing.assert_array_equal(test_ids,d['test_ids'])
        pred=classes[d['all_three_test'].argmax(1)]
    group=['falafel','shawarma','tacos']
    weights=ROOT/'.cache/clip/ViT-L-14-336px.pt'
    with weights.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==CLIP_LARGE_SHA256
    model,preprocess=clip.load(str(weights),device='cpu',jit=False)
    model=model.float().requires_grad_(False).eval().to(device)
    if device.type!='cpu':
        clip.model.convert_weights(model)
    with ZipFile(args.data_zip) as archive, torch.inference_mode():
        rows=read_csv(archive,'train.csv',['id','label'])
        np.testing.assert_array_equal(ids,[r['id'] for r in rows])
        np.testing.assert_array_equal(y,[r['label'] for r in rows])
        np.testing.assert_array_equal(test_ids,[r['id'] for r in read_csv(archive,'test.csv',['id'])])
        for split,names in [('train',ids[np.isin(y,group)]),('test',test_ids[np.isin(pred,group)])]:
            features=[]
            start=time.monotonic()
            for i in range(0,len(names),4):
                batch=names[i:i+4]
                pixels=torch.stack([preprocess(im) for item in batch for im in crops(get_image(archive,split,item))])
                x=model.encode_image(pixels.to(device)).float()
                features.append(torch.nn.functional.normalize(x,dim=-1).cpu().numpy().reshape(len(batch),5,-1))
                if i%60==0 or i+4>=len(names):
                    print(split,i+len(batch),len(names),round(time.monotonic()-start,2),flush=True)
            x=np.concatenate(features)
            assert np.isfinite(x).all()
            save_cache(out/f'crops_{split}.npz',ids=names,features=x)
if __name__=='__main__':
    main()
