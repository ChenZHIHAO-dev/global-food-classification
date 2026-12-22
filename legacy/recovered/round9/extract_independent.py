"""Serial extraction for locally cached Round 9 high resolution models."""
from __future__ import annotations
import gc, io, json, time
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import torch
import torch.nn.functional as F
import timm
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[3]
ZIP = Path("/Users/czh/Downloads/全球特色美食图像分类.zip")
OUT = ROOT / "outputs/round9_hetero"
CACHE = OUT / "cache"
SEED = 42
torch.manual_seed(SEED)

def csv_rows(z, name):
    import csv
    return list(csv.DictReader(io.TextIOWrapper(z.open(name), encoding="utf-8-sig")))

def images(z, split, ids):
    out = []
    for image_id in ids:
        with Image.open(io.BytesIO(z.read(f"{split}_images/{image_id}"))) as im:
            im = im.convert("RGB")
            short = min(im.size)
            side = int(round(short * .85))
            left, top = (im.width-side)//2, (im.height-side)//2
            crop = im.crop((left, top, left+side, top+side))
            out.extend((im, ImageOps.mirror(im), crop, ImageOps.mirror(crop)))
    return out

def extract(name, prefix, batch_size=4):
    paths = [CACHE / f"{prefix}_{s}_4view.npz" for s in ("train","test")]
    with ZipFile(ZIP) as z:
        rows = {"train": csv_rows(z,"train.csv"), "test": csv_rows(z,"test.csv")}
        ids = {s: np.asarray([r["id"] for r in rows[s]]) for s in rows}
        if all(p.exists() for p in paths):
            return {"model":name, "status":"cached", "paths":[str(p) for p in paths]}
        started = time.monotonic()
        model = timm.create_model(name, pretrained=True, num_classes=0)
        model.eval()
        cfg = timm.data.resolve_model_data_config(model)
        prep = timm.data.create_transform(**cfg, is_training=False)
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        model.to(device)
        result = {}
        try:
            for split in ("train","test"):
                rows_out = []
                image_ids = ids[split]
                for start in range(0,len(image_ids),batch_size):
                    current = image_ids[start:start+batch_size]
                    expanded = images(z,split,current)
                    parts = []
                    for j in range(0,len(expanded),batch_size):
                        x = torch.stack([prep(im) for im in expanded[j:j+batch_size]]).to(device)
                        with torch.inference_mode():
                            out = model.forward_features(x)
                            if isinstance(out,(tuple,list)): out=out[-1]
                            if out.ndim == 4:
                                feat = out.mean(dim=(2,3))
                            elif out.ndim == 3:
                                feat = out[:,0] if getattr(model,"num_prefix_tokens",0)>0 else out.mean(1)
                            else:
                                feat = out
                            parts.append(F.normalize(feat.float(),dim=1).cpu().numpy())
                    arr = np.concatenate(parts).reshape(len(current),4,-1).mean(1)
                    arr /= np.linalg.norm(arr,axis=1,keepdims=True).clip(1e-8)
                    rows_out.append(arr.astype(np.float32))
                    done=min(start+batch_size,len(image_ids))
                    if done == len(image_ids) or done % 64 == 0:
                        print(f"{prefix}/{split}: {done}/{len(image_ids)} {time.monotonic()-started:.1f}s",flush=True)
                features=np.concatenate(rows_out)
                if not np.isfinite(features).all():
                    raise ValueError(f"{prefix}/{split} nonfinite")
                tmp=paths[0 if split=="train" else 1].with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez_compressed(f,ids=ids[split],features=features,model=name,
                                        views=np.asarray(["original","flip","crop85","crop85_flip"]))
                tmp.replace(paths[0 if split=="train" else 1])
                result[split]={"shape":list(features.shape),"finite":True}
        finally:
            del model
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        result.update({"model":name,"status":"extracted","seconds":time.monotonic()-started,
                       "paths":[str(p) for p in paths]})
        return result

def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    manifest_path=CACHE/"manifest.json"
    try:
        manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {"seed":SEED,"models":[]}
    except Exception:
        manifest={"seed":SEED,"models":[]}
    for name,prefix in [("naflexvit_so400m_patch16_siglip.v2_webli","naflex_siglip"),
                        ("eva02_large_patch14_448.mim_m38m_ft_in22k_in1k","eva")]:
        try:
            item=extract(name,prefix)
        except Exception as exc:
            item={"model":name,"status":"failed","error":f"{type(exc).__name__}: {exc}"}
        manifest["models"]=[m for m in manifest["models"] if m.get("model")!=name]
        manifest["models"].append(item)
        manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
        print(json.dumps(item,ensure_ascii=False),flush=True)
        if item.get("status")=="failed":
            continue
    print(json.dumps(manifest,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
