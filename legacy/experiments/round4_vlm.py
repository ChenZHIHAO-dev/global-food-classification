"""Run a local vision-language model on automatically selected ambiguous images."""

import argparse
import hashlib
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import mlx.core as mx
from PIL import Image
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "round4"
MODEL_ID = "mlx-community/Qwen3-VL-2B-Instruct-4bit"
MODEL_REVISION = "9c4f5209e57b31f4b9dfba735de3fb983739c9cc"
MODEL_DIR = ROOT / ".cache" / "qwen3-vl-2b"
DESCRIPTIONS = {
    "burger": "hamburger or cheeseburger, a round bread bun with a patty",
    "churros": "churros, elongated ridged fried dough pastry, often coated in sugar",
    "crepes": "crepes, thin smooth French pancakes, folded or rolled, sweet or savory",
    "falafel": "falafel, fried chickpea or fava-bean balls or patties, sometimes served in pita or a wrap",
    "hot_dog": "hot dog, a long sausage served inside a long bread bun",
    "pad_thai": "pad thai, Thai stir-fried rice noodles, often with peanuts, bean sprouts and lime",
    "pani_puri": "pani puri or golgappa, small hollow spherical crispy Indian snacks",
    "pretzel": "pretzel, a twisted or knotted baked bread snack",
    "shawarma": "shawarma, sliced or shaved roasted meat served in a flatbread wrap or a platter",
    "tacos": "Mexican tacos, small folded tortillas with loose fillings, usually open along one side",
}


def build_prompt(labels, pairwise=False):
    options = "\n".join(f"{chr(65+i)}. {DESCRIPTIONS[label]}" for i, label in enumerate(labels))
    if pairwise:
        prefix = (
            "Compare the two food types below. Identify the recognizable main dish from its visual ingredients "
            "and preparation, even if it is wrapped in bread or served on a plate. "
        )
    else:
        prefix = (
            "Identify the main food pictured in this image. Choose the single best category based on the food's "
            "ingredients, form and preparation. For wraps, distinguish chickpea-based falafel, shaved meat shawarma, "
            "Mexican tacos, and thin pancakes. Ignore side dishes. "
        )
    return f"{prefix}\n{options}\nReply with exactly one capital letter from the options, without explanation."


def letter_tokens(tokenizer, letter):
    tokens = set()
    for text in (letter, " " + letter):
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if len(encoded) == 1:
            tokens.add(encoded[0])
    if not tokens:
        raise ValueError(f"Cannot encode the single-letter option {letter}")
    return sorted(tokens)


def classify(model, processor, image, labels, pairwise=False):
    prompt = apply_chat_template(processor, model.config, build_prompt(labels, pairwise), num_images=1)
    result = generate(model, processor, prompt, [image], max_tokens=1, temperature=0.0, verbose=False)
    logits = np.asarray(result.logprobs.astype(mx.float32)).reshape(-1).astype(np.float64)
    tokenizer = processor.tokenizer
    scores = []
    for i in range(len(labels)):
        indices = letter_tokens(tokenizer, chr(65+i))
        scores.append(float(np.logaddexp.reduce(logits[indices])))
    scores = np.asarray(scores)
    probabilities = np.exp(scores - np.logaddexp.reduce(scores))
    ranked = np.argsort(scores)[::-1]
    return {
        "label": labels[ranked[0]],
        "margin": float(scores[ranked[0]] - scores[ranked[1]]),
        "probability": float(probabilities[ranked[0]]),
        "letter_mass": float(np.exp(np.logaddexp.reduce(scores))),
        "scores": {label: float(score) for label, score in zip(labels, scores)},
        "generated_text": result.text,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-zip", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test limit")
    args = parser.parse_args()
    gate = json.loads((OUT / "gate.json").read_text(encoding="utf-8"))["rows"]
    selected = [row for row in gate if row["selected"]]
    output = OUT / "vlm_predictions.jsonl"
    completed = {}
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            result = json.loads(line)
            completed[(result["split"], result["id"])] = result
    print(f"Loading {MODEL_ID}, revision {MODEL_REVISION}", flush=True)
    model, processor = load(str(MODEL_DIR), trust_remote_code=False)
    print("Local Qwen VLM ready", flush=True)
    started = time.monotonic()
    count = 0
    with ZipFile(args.data_zip) as archive, output.open("a", encoding="utf-8") as file:
        for row in selected:
            key = (row["split"], row["id"])
            if key in completed:
                continue
            with Image.open(io.BytesIO(archive.read(f"{row['split']}_images/{row['id']}"))) as source:
                image = source.convert("RGB")
                scale = 448 / max(image.size)
                image = image.resize(tuple(max(28, round(side * scale)) for side in image.size), Image.Resampling.BICUBIC)
            # The second prompt is reserved for decisions that contradict the incumbent.
            primary = classify(model, processor, image, sorted(DESCRIPTIONS))
            alternative = None
            if primary["label"] != row["incumbent"]:
                labels = [row["incumbent"], primary["label"]]
                if hashlib.sha256(row["id"].encode()).digest()[0] % 2:
                    labels.reverse()
                alternative = classify(model, processor, image, labels, pairwise=True)
            record = {"split": row["split"], "id": row["id"], "primary": primary, "pairwise": alternative}
            file.write(json.dumps(record) + "\n")
            file.flush()
            completed[key] = record
            count += 1
            if count == 1 or count % 20 == 0 or len(completed) == len(selected):
                print(f"VLM {len(completed)}/{len(selected)} ({time.monotonic() - started:.1f}s this run)", flush=True)
            if args.limit is not None and count >= args.limit:
                break


if __name__ == "__main__":
    main()
