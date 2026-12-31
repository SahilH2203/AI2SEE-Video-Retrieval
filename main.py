import argparse
from views import MODES, views, score_views
import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image, ImageDraw, ImageOps, ImageFont

os.environ.setdefault("USE_TF", "0")
MODEL = "openai/clip-vit-base-patch16"

def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def samples(path, fps):
    import av
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        start = stream.start_time
        tick = 0
        for frame in video.decode(stream):
            if frame.pts is None:
                raise ValueError(f"Missing presentation timestamp in {path}")
            if start is None:
                start = frame.pts
            t = float((frame.pts - start) * stream.time_base)
            if t + 1e-8 >= tick / fps:
                yield t, frame.to_image()
                tick = int((t + 1e-8) * fps) + 1

class Encoder:
    def __init__(self, revision="57c216476eefef5ab752ec549e440a49ae4ae5f3"):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.device = os.getenv("CLIP_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.name = torch.cuda.get_device_name(0) if self.device == "cuda" else "CPU"
        self.model = CLIPModel.from_pretrained(MODEL, revision=revision).to(self.device).eval()
        self.revision = getattr(self.model.config, "_commit_hash", None) or revision or "main"
        self.processor = CLIPProcessor.from_pretrained(MODEL, revision=self.revision)

    def encode(self, images=None, text=None):
        with self.torch.inference_mode():
            if images is not None:
                x = self.processor(images=images, return_tensors="pt").to(self.device)
                features = self.model.get_image_features(**x)
            else:
                x = self.processor(text=text, padding=True, truncation=True,
                                   max_length=77, return_tensors="pt").to(self.device)
                features = self.model.get_text_features(**x)
            return self.torch.nn.functional.normalize(features.float(), dim=-1).cpu().numpy()

def sync(enc):
    if str(enc.device).startswith("cuda"):
        enc.torch.cuda.synchronize(enc.device)

def build(args):
    start = perf_counter()
    files = sorted(p for p in args.videos.iterdir() if p.suffix.lower() == ".mp4")
    if not files or args.fps <= 0:
        raise ValueError("Supply MP4 files and a positive sampling rate")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    enc = Encoder()
    batch = args.batch or (16 if enc.device == "cuda" else 4)
    if batch < 1:
        raise ValueError("Invalid batch size")
    multi = getattr(args, "multi", False)
    nviews = 8 if multi else 1
    sync(enc)
    ready = perf_counter()
    rows, vectors, pending, counts = [], [], [], {}
    # Pack previews into one file so search needs no access to source clips.
    with (out / "previews.bin").open("wb") as previews:
        for p in files:
            before = len(rows)
            for t, im in samples(p, args.fps):
                offset = previews.tell()
                preview = ImageOps.contain(im, (480, 270))
                preview.save(previews, format="JPEG", quality=88)
                rows.append([p.stem, t, offset, previews.tell() - offset])
                for view in (views(im) if multi else (im,)):
                    pending.append(view)
                    if len(pending) == batch:
                        vectors.append(enc.encode(images=pending))
                        pending.clear()
            counts[p.stem] = len(rows) - before
            if not counts[p.stem]:
                raise ValueError(f"No frames in {p}")
            print(p.stem, counts[p.stem], "samples", flush=True)
        if pending:
            vectors.append(enc.encode(images=pending))
    array = np.concatenate(vectors)
    if len(array) != len(rows)*nviews:
        raise ValueError("Frame and view counts differ")
    if multi:
        array = array.reshape(len(rows), nviews, -1)
    np.save(out / "vectors.npy", array)
    save(out / "frames.json", rows)
    save(out / "model.json", dict(model=MODEL, revision=enc.revision, fps=args.fps))
    sizes = {f:(out / f).stat().st_size for f in
             ("vectors.npy", "frames.json", "model.json", "previews.bin")}
    sync(enc)
    metrics = dict(model=MODEL, revision=enc.revision, device=enc.name, batch=batch,
                   views_per_frame=nviews, embeddings=len(rows)*nviews,
                   fps=args.fps, frames_processed=len(rows), per_video=counts,
                   index_bytes=sum(sizes.values()), components_bytes=sizes,
                   model_setup_s=ready-start, indexing_s=perf_counter()-ready,
                   total_s=perf_counter()-start)
    save(out / "build_metrics.json", metrics)
    print(metrics)

def rank(q, vector, matrix, rows, mode="center"):
    scores = score_views(matrix, vector, mode)
    i = int(scores.argmax())
    video, t = rows[i][:2]
    return i, dict(id=q["id"], status="FOUND", video_id=video,
                   time_s=round(t, 6), score=float(scores[i]))

def sheet(path, hits, rows, index):
    import io
    canvas = Image.new("RGB", (960, 310*((len(hits)+1)//2)), "#141a25")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=17)
    with (index / "previews.bin").open("rb") as f:
        for j, (i, a) in enumerate(hits):
            x, y = 480*(j%2), 310*(j//2)
            if a["status"]=="NOT_FOUND":
                draw.text((x+20,y+130),f"{a['id']}   NOT_FOUND",font=font,fill="white")
                continue
            offset, size = rows[i][2:]
            f.seek(offset)
            im = Image.open(io.BytesIO(f.read(size)))
            canvas.paste(im, (x+(480-im.width)//2, y+(270-im.height)//2))
            label = f"{a['id']}   {a['video_id']}   {a['time_s']:.3f} s   {a['score']:.4f}"
            draw.text((x+10,y+277), label, font=font, fill="white")
    canvas.save(path, quality=92)

def search(args):
    root = args.index
    queries = read(args.queries)
    if not queries:
        return save(args.out, [])
    meta = read(root / "model.json")
    if meta["model"] != MODEL:
        raise ValueError("Model mismatch")
    matrix = np.load(root / "vectors.npy", allow_pickle=False)
    rows = read(root / "frames.json")
    if len(matrix) != len(rows):
        raise ValueError("Index and metadata differ in length")
    enc = Encoder(meta["revision"])
    mode = getattr(args, "mode", None) or ("center" if matrix.ndim == 2 else "selected")
    policy = getattr(args, "policy", "off")
    records = []
    if policy=="temporal":
        from temporal import Engine
        cutoff=read(Path(__file__).with_name("contrast_config.json"))["threshold"]
        engine=Engine(enc,matrix,rows,cutoff)
        predictions=[engine.query(q) for q in queries]
        save(args.out,[a for _,a,_ in predictions])
        dest=args.out.parent/"results"
        dest.mkdir(parents=True,exist_ok=True)
        save(dest/"temporal.json",[r for _,_,r in predictions])
        sheet(dest/"contact_sheet.jpg",[(i,a) for i,a,_ in predictions],rows,root)
        return
    if policy in ("contrast", "probe"):
        from contrast import measure, choose
        cfg = Path(__file__).with_name("contrast_config.json")
        threshold = -10.0 if policy == "probe" else read(cfg)["threshold"]
        MODEL_ID, REV = "clip-phrase-consistency", meta["revision"]
    elif policy != "off":
        from rejection import evidence, decide
        from verify_model import Verifier, MODEL_ID, REV
        threshold = 0.0
        cfg = Path(__file__).with_name("rejection_config.json")
        if policy == "calibrated" and cfg.exists():
            threshold = read(cfg)["itm"]
        verifier = Verifier(enc.device)
    def run(q):
        v = enc.encode(text=[q["text"]])[0]
        if policy == "off":
            return rank(q, v, matrix, rows, mode), v
        if policy in ("contrast","probe"):
            rec = measure(q,v,matrix,rows,mode,enc)
            records.append(rec)
            return choose(rec,threshold),v
        rec = evidence(q, v, matrix, rows, mode, root, verifier)
        records.append(rec)
        return decide(rec, threshold), v
    run(queries[0])
    records.clear()
    times, hits, texts = [], [], []
    for q in queries:
        start = perf_counter()
        hit, v = run(q)
        hits.append(hit)
        texts.append(v)
        times.append(1000*(perf_counter()-start))
    save(args.out, [a for _, a in hits])
    dest = args.out.parent / "results"
    dest.mkdir(exist_ok=True)
    sheet(dest / "contact_sheet.jpg", hits, rows, root)
    metrics = read(root / "build_metrics.json")
    metrics.update(mode=mode, search_device=enc.name, warm_ms=times,
                   warm_mean_ms=float(np.mean(times)), warm_median_ms=float(np.median(times)))
    if policy != "off":
        metrics.update(verifier=MODEL_ID, verifier_revision=REV, threshold=threshold)
        save(dest/"diagnostics.json", records)
    save(dest / "metrics.json", metrics)
    print(metrics)
    if getattr(args, "baseline", None):
        compare(args.baseline, args.out.parent, rows, queries, texts, matrix, hits, root)

def compare(old, folder, rows, queries, texts, matrix, hits, root):
    # Re-score the exact same sampled frames, including both winning frames.
    before = read(old)
    if [q["id"] for q in queries] != [a["id"] for a in before]:
        raise ValueError("Baseline and query IDs must match in order")
    lookup = {(r[0],round(r[1],6)):i for i,r in enumerate(rows)}
    pairs, report = [], []
    for q, v, a, (j,b) in zip(queries, texts, before, hits):
        i = lookup[(a["video_id"], a["time_s"])]
        pairs.extend([(i,dict(a,id=str(a["id"])+" before")),
                      (j,dict(b,id=str(b["id"])+" after"))])
        item = dict(id=q["id"], changed=i!=j)
        for mode in MODES:
            scores = score_views(matrix,v,mode)
            k = int(scores.argmax())
            item[mode] = dict(video_id=rows[k][0], time_s=round(rows[k][1],6),
                              score=float(scores[k]),
                              old_frame_rank=1+int((scores>scores[i]).sum()),
                              new_frame_rank=1+int((scores>scores[j]).sum()))
        report.append(item)
    save(folder/"comparison.json", report)
    sheet(folder/"before_after.jpg", pairs, rows, root)

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(required=True)
    p = sub.add_parser("index")
    p.add_argument("--videos", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fps", type=float, default=4)
    p.add_argument("--batch", type=int)
    p.add_argument("--center-only", dest="multi", action="store_false", default=True)
    p.set_defaults(func=build)
    p = sub.add_parser("search")
    for key in ("index", "queries", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--policy", choices=["off","raw","calibrated","contrast","probe","temporal"], default="temporal")
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--baseline", type=Path, help="Frozen answers for paired comparison")
    p.set_defaults(func=search)
    args = cli.parse_args()
    if getattr(args,"baseline",None) and args.policy!="off":
        cli.error("For the Stage 2 paired comparison use --policy off")
    args.func(args)
