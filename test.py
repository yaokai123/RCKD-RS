"""Student-only evaluation with a reusable CSV image/crop manifest."""

import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path
from statistics import mean

import torch
from PIL import Image
from pytorch_msssim import ms_ssim
from torchvision.transforms import functional as TF

from codec import ScaleHyperpriorsAutoEncoder, read_weights


def center_crop(path):
    with Image.open(path) as im:
        w, h = im.size
    if min(w, h) < 256:
        raise ValueError(f"Image smaller than 256x256: {path}")
    return dict(
        original_width=w,
        original_height=h,
        crop_left=(w - 256) // 2,
        crop_top=(h - 256) // 2,
        crop_width=256,
        crop_height=256,
    )


def prepare_test_images(root, manifest, manifest_out, count=100, seed=100):
    root = root.resolve(strict=True)
    if manifest:
        with manifest.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        files = []
        for folder, dirs, names in os.walk(root):
            dirs.sort()
            for name in sorted(names):
                if name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
                    files.append((Path(folder) / name).relative_to(root).as_posix())
        if len(files) < count:
            raise ValueError(f"Found {len(files)} images, expected at least {count}")
        rows = [
            dict(image_id=p, image_name=Path(p).name, relative_path=p, seed=seed)
            for p in random.Random(seed).sample(files, count)
        ]

    if len(rows) != count or count < 1:
        raise ValueError(f"Manifest contains {len(rows)} rows, expected {count} positive samples")
    items, ids, paths = [], set(), set()
    for row in rows:
        key, rel = row.get("image_id"), row.get("relative_path")
        if not key or not rel or Path(rel).is_absolute():
            raise ValueError("Each row needs an image_id and a relative_path")
        path = (root / rel).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Invalid path: {rel}")
        if key in ids or path in paths:
            raise ValueError(f"Duplicate ID or image: {key}")
        ids.add(key)
        paths.add(path)
        crop = center_crop(path)
        for field, value in crop.items():
            if row.get(field) not in (None, "") and int(row[field]) != value:
                raise ValueError(f"{key}: {field} differs from the 256x256 center-crop protocol")
        row.update(crop)
        items.append((row, path))
    if manifest_out:
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        with manifest_out.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return items


def timed(device, fn, *args):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    out = fn(*args)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return out, time.perf_counter() - start


@torch.inference_mode()
def inference(model, x, real_bit=False):
    pixels = x.size(0) * x.size(2) * x.size(3)
    enc_time = dec_time = forward_time = None
    if real_bit:
        coded, enc_time = timed(x.device, model.compress, x)
        output, dec_time = timed(x.device, model.decompress, coded["strings"], coded["shape"])
        bpp = 8 * sum(len(s) for stream in coded["strings"] for s in stream) / pixels
    else:
        output, forward_time = timed(x.device, model, x)
        bpp = -sum(v.log2().sum().item() for v in output["likelihoods"].values()) / pixels
    rec = output["x_hat"].clamp(0, 1)
    mse = (x - rec).square().mean().item()
    a, b = (x * 255).round(), (rec * 255).round()
    mse8 = (a - b).square().mean().item()
    psnr = 10 * math.log10(255**2 / mse8) if mse8 > 0 else None
    score = ms_ssim(a, b, data_range=255).item()
    return rec, {
        "mse": mse,
        "psnr": psnr,
        "ms-ssim": score,
        "bpp": bpp,
        "encoding_time": enc_time,
        "decoding_time": dec_time,
        "forward_time": forward_time,
    }


def write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-i", "--input", required=True, type=Path)
    p.add_argument("-o", "--output", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--lambda", dest="lmbda", type=float)
    p.add_argument("--op_id", "--op-id", type=int, default=0)
    p.add_argument("--save", action="store_true", help="Save reconstructed RGB PNG files")
    p.add_argument("--real_bit", "--real-bit", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--seed", type=int, default=100)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--manifest", type=Path)
    group.add_argument("--manifest_out", "--manifest-out", type=Path)
    args = p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        p.error("Use a separate empty output directory for each operating point")
    state, trained_lambda = read_weights(args.checkpoint, student=True)
    if args.lmbda is None:
        args.lmbda = trained_lambda
    if args.lmbda is None or not 0 < args.lmbda < math.inf:
        p.error("Supply --lambda for a checkpoint without a stored operating point")
    if trained_lambda is not None and not math.isclose(trained_lambda, args.lmbda):
        p.error("--lambda conflicts with the checkpoint operating point")
    net = ScaleHyperpriorsAutoEncoder(N=192, M=320)
    net.load_state_dict(state, strict=True)
    net.eval()
    if args.real_bit:
        net.update(force=True)
    net.to(args.device)
    items = prepare_test_images(args.input, args.manifest, args.manifest_out, args.count, args.seed)
    args.output.mkdir(exist_ok=True, parents=True)
    settings = {
        "codec": "RCKD",
        "op_id": args.op_id,
        "lambda": args.lmbda,
        "rate_mode": "payload" if args.real_bit else "estimated",
    }
    results = []
    for i, (row, path) in enumerate(items, 1):
        left, top = row["crop_left"], row["crop_top"]
        with Image.open(path) as im:
            rgb = im.crop((left, top, left + 256, top + 256)).convert("RGB")
            x = TF.to_tensor(rgb).unsqueeze(0).to(args.device)
        rec, values = inference(net, x, args.real_bit)
        values["loss"] = values["bpp"] + args.lmbda * 255**2 * values["mse"]
        result = dict(settings, image_id=row["image_id"], image_name=path.name, **values)
        write_json(args.output / f"{i:04d}.json", result)
        if args.save:
            TF.to_pil_image((rec[0].cpu() * 255).round().byte()).save(args.output / f"{i:04d}.png")
        results.append(result)
        print(f"[{i}/{len(items)}] {path.name} bpp={values['bpp']:.5f} PSNR={values['psnr']}")

    summary = dict(settings, image_count=len(results))
    for field, label in [
        ("bpp", "bpp"),
        ("loss", "loss"),
        ("psnr", "psnr"),
        ("ms-ssim", "msssim"),
        ("encoding_time", "enc_time"),
        ("decoding_time", "dec_time"),
        ("forward_time", "forward_time"),
    ]:
        values = [row[field] for row in results]
        summary["mean_" + label] = mean(values) if None not in values else None
    s = summary["mean_msssim"]
    summary["mean_msssim_dB"] = -10 * math.log10(1 - s) if s < 1 else None
    write_json(args.output / "dataset_result.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
