"""Classify ambiguous images with labeled in-fold reference examples."""

import argparse
import hashlib
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

import mlx.core as mx
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template

from round4_vlm import DESCRIPTIONS, MODEL_DIR, OUT, letter_tokens


def image_from(archive, split, item, size=336):
    with Image.open(io.BytesIO(archive.read(f"{split}_images/{item}"))) as source:
        image = source.convert("RGB")
        scale = size / max(image.size)
        return image.resize(tuple(max(28, round(side * scale)) for side in image.size), Image.Resampling.BICUBIC)


def classify_with_references(model, processor, archive, row, labels, reference_index=0):
    references = [image_from(archive, "train", row["references"][label][reference_index]["id"]) for label in labels]
    images = references + [image_from(archive, row["split"], row["id"], size=448)]
    # A single labeled montage avoids version-specific multi-image token alignment issues.
    panel_size, caption_height = 320, 36
    montage = Image.new("RGB", (panel_size * 2, (panel_size + caption_height) * 2), "white")
    draw = ImageDraw.Draw(montage)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 23)
    for index, image in enumerate(images):
        x = (index % 2) * panel_size
        y = (index // 2) * (panel_size + caption_height)
        caption = f"REFERENCE {chr(65+index)}" if index < len(labels) else "QUERY"
        draw.text((x + 12, y + 5), caption, font=font, fill="black")
        panel = ImageOps.pad(image, (panel_size, panel_size), color=(128, 128, 128))
        montage.paste(panel, (x, y + caption_height))
    options = "\n".join(f"Reference image {i+1}: {chr(65+i)}. {DESCRIPTIONS[label]}" for i, label in enumerate(labels))
    prompt = (
        f"This image is a montage with {len(labels)} labeled reference panels and one panel marked QUERY.\n{options}\n"
        f"Classify only the QUERY panel. Compare its main dish, visible ingredients and preparation "
        "with the labeled examples. Choose the single matching category of the LAST image. "
        "Reply with exactly one capital letter for the category."
    )
    formatted = apply_chat_template(processor, model.config, prompt, num_images=1)
    result = generate(model, processor, formatted, [montage], max_tokens=1, temperature=0.0, verbose=False)
    logits = np.asarray(result.logprobs.astype(mx.float32)).reshape(-1).astype(np.float64)
    scores = np.array([
        float(np.logaddexp.reduce(logits[letter_tokens(processor.tokenizer, chr(65+i))]))
        for i in range(len(labels))
    ])
    probabilities = np.exp(scores - np.logaddexp.reduce(scores))
    ranked = np.argsort(scores)[::-1]
    return {
        "label": labels[ranked[0]],
        "probability": float(probabilities[ranked[0]]),
        "margin": float(scores[ranked[0]] - scores[ranked[1]]),
        "generated_text": result.text,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-zip", type=Path, required=True)
    args = parser.parse_args()
    gate = json.loads((OUT / "gate.json").read_text())["rows"]
    selected = [row for row in gate if row["selected"]]
    output = OUT / "reference_vlm_predictions.jsonl"
    completed = {}
    if output.exists():
        for line in output.read_text().splitlines():
            record = json.loads(line)
            completed[(record["split"], record["id"])] = record
    model, processor = load(str(MODEL_DIR), trust_remote_code=False)
    print("Reference-based Qwen inference ready", flush=True)
    started = time.monotonic()
    count = 0
    with ZipFile(args.data_zip) as archive, output.open("a", encoding="utf-8") as file:
        for row in selected:
            key = (row["split"], row["id"])
            if key in completed:
                continue
            labels = list(row["candidates"])
            rotation = hashlib.sha256(row["id"].encode()).digest()[0] % len(labels)
            labels = labels[rotation:] + labels[:rotation]
            primary = classify_with_references(model, processor, archive, row, labels)
            confirmed = None
            if primary["label"] != row["incumbent"]:
                pair = [row["incumbent"], primary["label"]]
                if rotation % 2:
                    pair.reverse()
                confirmed = classify_with_references(model, processor, archive, row, pair, reference_index=1)
            record = {"id": row["id"], "split": row["split"], "primary": primary, "pairwise": confirmed}
            file.write(json.dumps(record) + "\n")
            file.flush()
            completed[key] = record
            count += 1
            if count == 1 or count % 20 == 0 or len(completed) == len(selected):
                print(f"Reference VLM {len(completed)}/{len(selected)} ({time.monotonic() - started:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
