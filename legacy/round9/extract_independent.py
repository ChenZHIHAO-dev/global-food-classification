"""Resume serial, offline extraction for locally cached Round 9 models.

Select a model explicitly. A file lock prevents overlapping heavyweight runners.
The NaFlex native cache is separate from the earlier fixed-size feature cache.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import gc
import io
import json
import random
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors.torch import load_file
from timm.data.naflex_dataset import NaFlexCollator

ROOT = Path(__file__).resolve().parents[2]
ZIP = Path('/Users/czh/Downloads/全球特色美食图像分类.zip')
CACHE = ROOT / 'outputs/round9_hetero/cache'
SEED = 42
VIEWS = np.asarray(['original', 'flip', 'crop85', 'crop85_flip'])
MODELS = {
    'naflex': ('naflexvit_so400m_patch16_siglip.v2_webli', 'naflex_native'),
    'eva': ('eva02_large_patch14_448.mim_m38m_ft_in22k_in1k', 'eva'),
}


def atomic_npz(path, **values):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **values)
    temporary.replace(path)


def update_manifest(item):
    path = CACHE / 'manifest.json'
    manifest = json.loads(path.read_text()) if path.exists() else {'seed': SEED, 'models': []}
    manifest['models'] = [entry for entry in manifest['models']
                          if entry.get('model') != item['model']]
    manifest['models'].append(item)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    temporary.replace(path)


def read_ids(archive, split):
    with archive.open(f'{split}.csv') as stream:
        rows = csv.DictReader(io.TextIOWrapper(stream, encoding='utf-8-sig'))
        return np.asarray([row['id'] for row in rows])


def make_views(archive, split, image_id):
    with Image.open(io.BytesIO(archive.read(f'{split}_images/{image_id}'))) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
    width = max(1, round(image.width * .85))
    height = max(1, round(image.height * .85))
    left = (image.width - width) // 2
    top = (image.height - height) // 2
    crop = image.crop((left, top, left + width, top + height))
    return image, ImageOps.mirror(image), crop, ImageOps.mirror(crop)


def cached_weights(name):
    repository = Path.home() / '.cache/huggingface/hub' / ('models--timm--' + name)
    snapshots = sorted((repository / 'snapshots').glob('*/model.safetensors'))
    if snapshots:
        return snapshots[-1], snapshots[-1].parent.name
    blobs = [path for path in (repository / 'blobs').glob('*')
             if path.is_file() and path.stat().st_size > 100_000_000]
    if len(blobs) != 1:
        raise FileNotFoundError(f'Expected one complete local checkpoint for {name}, found {len(blobs)}')
    refs = repository / 'refs/main'
    revision = refs.read_text().strip() if refs.exists() else 'unknown'
    return blobs[0], revision


def normalized_view_average(tensor):
    normalized = F.normalize(tensor.float(), dim=1)
    return F.normalize(normalized.mean(dim=0, keepdim=True), dim=1).cpu().numpy()[0]


def extract_views(model, transform, views, device, native, precision):
    if native:
        collator = NaFlexCollator(max_seq_len=576)
        batch, _ = collator([(transform(view), 0) for view in views])
        inputs = {key: value.to(device) for key, value in batch.items()
                  if isinstance(value, torch.Tensor)}
    else:
        inputs = torch.stack([transform(view) for view in views]).to(device)
    autocast = torch.autocast(device_type='mps', dtype=torch.float16) if precision == 'float16' else contextlib.nullcontext()
    with torch.inference_mode(), autocast:
        if native:
            tokens = model.forward_features(**inputs)
            primary = model.forward_head(**tokens, pre_logits=True)
            mask = tokens['patch_valid'].unsqueeze(-1)
            patches = (tokens['patches'] * mask).sum(1) / mask.sum(1).clamp_min(1)
            pooled = patches
        else:
            tokens = model.forward_features(inputs)
            primary = model.forward_head(tokens, pre_logits=True)
            prefix = int(getattr(model, 'num_prefix_tokens', 0))
            if tokens.ndim == 3 and prefix:
                pooled = torch.cat((tokens[:, 0], tokens[:, prefix:].mean(1)), dim=1)
            else:
                pooled = primary
    return normalized_view_average(primary), normalized_view_average(pooled)


def validate_cache(path, ids, signature):
    with np.load(path) as cached:
        if 'signature' not in cached or str(cached['signature']) != signature:
            raise RuntimeError(f'Cache configuration differs for {path.name}')
        stored_ids = cached['ids']
        if not np.array_equal(stored_ids, ids[:len(stored_ids)]):
            raise RuntimeError(f'Cache ID order differs for {path.name}')
        features = cached['features'].copy()
        pooled = cached['pooled_features'].copy()
    if not np.isfinite(features).all() or not np.isfinite(pooled).all():
        raise ValueError(f'Nonfinite feature cache {path.name}')
    return features, pooled


def extract(key, checkpoint_every):
    name, prefix = MODELS[key]
    native = key == 'naflex'
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    precision = 'float16' if device.type == 'mps' else 'float32'
    weights, revision = cached_weights(name)
    configuration = {'model': name, 'revision': revision, 'views': VIEWS.tolist(),
                     'crop': 'center85_percent_each_axis', 'exif_transpose': True,
                     'preprocessing': 'native_aspect_sequence576' if native else 'native448',
                     'precision': precision, 'seed': SEED}
    signature = json.dumps(configuration, sort_keys=True)
    paths = {split: CACHE / f'{prefix}_{split}_4view.npz' for split in ('train', 'test')}
    started = time.monotonic()
    result = {**configuration, 'status': 'running', 'device': str(device), 'splits': {}}
    model = None
    try:
        with ZipFile(ZIP) as archive:
            ids = {split: read_ids(archive, split) for split in paths}
            complete = {}
            for split, path in paths.items():
                if path.exists():
                    features, pooled = validate_cache(path, ids[split], signature)
                    if len(features) != len(ids[split]):
                        raise RuntimeError(f'Incomplete final cache {path.name}')
                    complete[split] = {'shape': list(features.shape), 'pooled_shape': list(pooled.shape), 'finite': True}
            if len(complete) == 2:
                result.update(status='cached', splits=complete)
                return result
            model = timm.create_model(name, pretrained=False, num_classes=0)
            state = load_file(str(weights), device='cpu')
            missing, unexpected = model.load_state_dict(state, strict=False)
            allowed_unexpected = {'head.weight', 'head.bias'}
            if missing or set(unexpected) - allowed_unexpected:
                raise RuntimeError(f'Checkpoint mismatch, missing={missing}, unexpected={unexpected}')
            del state
            model.eval().to(device)
            config = timm.data.resolve_model_data_config(model)
            if native:
                transform = timm.data.create_transform(**config, is_training=False, naflex=True,
                                                       patchify=True, patch_size=16, max_seq_len=576)
            else:
                transform = timm.data.create_transform(**config, is_training=False)
            result['splits'].update(complete)
            for split, path in paths.items():
                if split in complete:
                    continue
                partial = path.with_name(path.stem + '_partial.npz')
                rows, pooled_rows = [], []
                if partial.exists():
                    features, pooled = validate_cache(partial, ids[split], signature)
                    rows.extend(features)
                    pooled_rows.extend(pooled)
                for index in range(len(rows), len(ids[split])):
                    views = make_views(archive, split, ids[split][index])
                    feature, pooled = extract_views(model, transform, views, device, native, precision)
                    if not np.isfinite(feature).all() or not np.isfinite(pooled).all():
                        raise ValueError(f'Nonfinite features at {split}/{ids[split][index]}')
                    rows.append(feature)
                    pooled_rows.append(pooled)
                    done = index + 1
                    if done % checkpoint_every == 0 or done == len(ids[split]):
                        atomic_npz(partial, ids=ids[split][:done], features=np.asarray(rows, dtype=np.float32),
                                   pooled_features=np.asarray(pooled_rows, dtype=np.float32),
                                   model=name, signature=signature, views=VIEWS)
                        print(f'{prefix}/{split} {done}/{len(ids[split])} elapsed={time.monotonic()-started:.1f}s', flush=True)
                partial.replace(path)
                features = np.asarray(rows)
                result['splits'][split] = {'shape': list(features.shape),
                                            'pooled_shape': list(np.asarray(pooled_rows).shape),
                                            'finite': True, 'norm_min': float(np.linalg.norm(features, axis=1).min()),
                                            'norm_max': float(np.linalg.norm(features, axis=1).max())}
        result['status'] = 'extracted'
        return result
    finally:
        result['seconds'] = time.monotonic() - started
        if model is not None:
            del model
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=MODELS, required=True)
    parser.add_argument('--checkpoint-every', type=int, default=8)
    args = parser.parse_args()
    if args.checkpoint_every < 1:
        parser.error('--checkpoint-every must be positive')
    CACHE.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    with (CACHE / 'feature_runner.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit('Another feature runner holds the lock') from exc
        for key in args.models:
            try:
                result = extract(key, args.checkpoint_every)
            except KeyboardInterrupt:
                result = {'model': MODELS[key][0], 'status': 'interrupted', 'seed': SEED}
                update_manifest(result)
                raise
            except Exception as exc:
                result = {'model': MODELS[key][0], 'status': 'failed', 'error': f'{type(exc).__name__}: {exc}', 'seed': SEED}
            update_manifest(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
