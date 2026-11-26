"""Sanity checks: does the VLM actually receive and use the image?

1. Image tokens are present in the model input.
2. Free-form description of an angiogram.
3. Same structured prompt on a black image and on noise (control).
4. Simple binary question left/right without JSON, on N syntax-test images.
"""
import argparse, json, random, sys, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, str(Path(__file__).parent))
from gt import build_syntax_gt
from run_vlm import SCHEMA, SYSTEM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--root", default="/home/user/data/arcade")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/sanity_check.json")
    args = ap.parse_args()

    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16).to(args.device).eval()
    proc = AutoProcessor.from_pretrained(args.model, min_pixels=256 * 28 * 28, max_pixels=512 * 512)

    def ask(img, text, system=None, max_new_tokens=200):
        msgs = []
        if system:
            msgs.append({"role": "system", "content": [{"type": "text", "text": system}]})
        msgs.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]})
        prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[prompt], images=[img], return_tensors="pt").to(args.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        ans = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return ans, inp

    gts = build_syntax_gt(args.root, "test")
    random.Random(0).shuffle(gts)
    res = {}

    # 1. image tokens
    img0 = Image.open(gts[0]["file"]).convert("RGB")
    ans, inp = ask(img0, "Describe this image in two sentences.", max_new_tokens=80)
    pad_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    n_img_tok = int((inp["input_ids"] == pad_id).sum())
    grid = inp["image_grid_thw"][0].tolist()
    res["image_tokens"] = {"count": n_img_tok, "grid_thw": grid, "expected": grid[0] * grid[1] * grid[2] // 4,
                           "pixel_values_shape": list(inp["pixel_values"].shape)}
    print("1. image tokens:", res["image_tokens"], flush=True)

    # 2. free description
    res["free_description"] = []
    for g in gts[:3]:
        a, _ = ask(Image.open(g["file"]).convert("RGB"), "What is shown in this image? Describe it in two sentences.", max_new_tokens=80)
        res["free_description"].append({"image_id": g["image_id"], "gt_side": g["side"], "answer": a})
        print("2.", g["image_id"], g["side"], "->", a, flush=True)

    # 3. controls with the structured prompt used in the experiment
    w = h = 504
    controls = {
        "angiogram": img0,
        "black": Image.new("RGB", (512, 512), (0, 0, 0)),
        "noise": Image.fromarray(np.random.RandomState(0).randint(0, 255, (512, 512, 3), dtype=np.uint8)),
    }
    res["controls"] = {}
    for name, im in controls.items():
        a, _ = ask(im, SCHEMA.format(w=w, h=h), system=SYSTEM, max_new_tokens=300)
        res["controls"][name] = a
        print(f"3. {name}:", a.replace("\n", " ")[:300], flush=True)

    # 4. binary question without JSON
    q = ("This is a coronary angiogram. Is the contrast injected into the LEFT coronary system "
         "(left main splitting into LAD and LCx) or into the RIGHT coronary artery (single long C-shaped vessel)? "
         "Answer with one word: left or right.")
    rows = []
    t0 = time.time()
    for g in gts[: args.n]:
        a, _ = ask(Image.open(g["file"]).convert("RGB"), q, max_new_tokens=4)
        a = a.strip().lower()
        pred = "left" if "left" in a else "right" if "right" in a else "other"
        rows.append({"image_id": g["image_id"], "gt": g["side"], "pred": pred, "raw": a})
    acc = sum(r["pred"] == r["gt"] for r in rows) / len(rows)
    from collections import Counter
    res["binary_side"] = {"n": len(rows), "accuracy": round(acc, 3),
                          "majority_baseline": round(Counter(r["gt"] for r in rows).most_common(1)[0][1] / len(rows), 3),
                          "pred_counts": dict(Counter(r["pred"] for r in rows)),
                          "confusion": {f"{k[0]}->{k[1]}": v for k, v in Counter((r["gt"], r["pred"]) for r in rows).items()},
                          "sec": round(time.time() - t0)}
    print("4. binary:", res["binary_side"], flush=True)
    json.dump(res, open(args.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
