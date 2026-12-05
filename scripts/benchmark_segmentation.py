"""Run one model per process on consented local photos; records cold/warm latency and RSS."""
import argparse
import json
import resource
import statistics
import time
from pathlib import Path
from PIL import Image, ImageOps
from rembg import new_session, remove

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["u2net_human_seg","birefnet-general-lite","birefnet-portrait","isnet-general-use"], required=True)
    p.add_argument("--images", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--alpha-matting", action="store_true")
    args = p.parse_args()
    if args.runs < 1:
        p.error("--runs must be positive")
    args.output.mkdir(parents=True,exist_ok=True)
    start = time.perf_counter()
    session = new_session(args.model, providers=["CPUExecutionProvider"])
    init = time.perf_counter()-start
    rows = []
    for i,path in enumerate(args.images):
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((2048,2048))
        elapsed = []
        for _ in range(args.runs):
            start = time.perf_counter()
            cutout = remove(img,session=session,alpha_matting=args.alpha_matting)
            elapsed.append(time.perf_counter()-start)
        cutout.save(args.output / f"{i:03d}-{args.model}.png")
        rows.append({"sample":i,"first_seconds":elapsed[0],"median_seconds":statistics.median(elapsed),"warm_median_seconds":statistics.median(elapsed[1:]) if len(elapsed)>1 else None})
    print(json.dumps({"model":args.model,"alpha_matting":args.alpha_matting,"initialization_seconds":init,"peak_rss_linux_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"samples":rows},indent=2))

if __name__=="__main__":
    main()
