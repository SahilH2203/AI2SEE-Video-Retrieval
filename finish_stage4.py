"""Offline, one-command checkpoint 4 runner. No network or Git mutations."""
import os
import sys
from time import perf_counter
START = perf_counter()
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import subprocess
import math
import io
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from main import read, save, Encoder, MODEL, sync, sheet
from temporal import Engine

OUT=Path("stage4")
INDEX=Path("index/stage2_multi")
QUESTIONS=Path("all_public.json")
BASE=OUT/"baseline"

def same(a,b):
    return len(a)==len(b) and all(
        all(x.get(k)==y.get(k) for k in ("id","status","video_id","time_s")) and
        math.isclose(x.get("score",0),y.get("score",0),abs_tol=1e-5)
        for x,y in zip(a,b))

def benchmark(name):
    qs=read(QUESTIONS)
    meta=read(INDEX/"model.json")
    rows=read(INDEX/"frames.json")
    matrix=np.load(INDEX/"vectors.npy",allow_pickle=False)
    if meta["model"]!=MODEL or matrix.shape[:2]!=(len(rows),8):
        raise ValueError("Expected Stage 2 multi-view index")
    cutoff=read(Path("contrast_config.json"))["threshold"]
    enc=Encoder(meta["revision"])
    engine=Engine(enc,matrix,rows,cutoff,cache=name=="cached")
    sync(enc)
    loaded=perf_counter()-START
    engine.query(qs[0])
    sync(enc)
    cold=perf_counter()-START
    engine.text._encode.cache_clear()
    def one_pass():
        predictions=[]
        timings=[]
        for q in qs:
            sync(enc)
            t=perf_counter()
            hit=engine.query(q)
            sync(enc)
            timings.append(1000*(perf_counter()-t))
            predictions.append(hit)
        return predictions,timings
    warmup,first=one_pass()
    timed=[]
    for _ in range(3):
        hits,ms=one_pass()
        if not same([a for _,a,_ in warmup],[a for _,a,_ in hits]):
            raise RuntimeError("Output changed between passes. Inspect GPU determinism.")
        timed.append(ms)
    meta_build=read(INDEX/"build_metrics.json")
    stats=dict(device=enc.name, model=MODEL,revision=meta["revision"],cutoff=cutoff,
        index_build=meta_build,index_folder_bytes=sum(p.stat().st_size for p in INDEX.iterdir() if p.is_file()),
        seconds_to_load=loaded,cold_s=cold,query_ids=[q["id"] for q in qs],
        warmup_ms=first,passes_ms=timed,warm_median_ms=float(np.median(timed)),
        warm_p95_ms=float(np.percentile(timed,95)),cache=engine.text.stats())
    folder=OUT/name
    save(folder/"metrics.json",stats)
    save(folder/"answers.json",[a for _,a,_ in hits])
    save(folder/"evidence.json",[r for _,_,r in hits])
    if name=="cached":
        sheet(folder/"contact_sheet.jpg",[(i,a) for i,a,_ in hits],rows,INDEX)
        strips(hits,rows,folder)
    print(name, "median / p95 ms:",stats["warm_median_ms"],stats["warm_p95_ms"],flush=True)

def strips(hits,rows,folder):
    cases=[(i,a,d) for i,a,d in hits if d["method"] in ("before","after","rise")]
    if not cases:
        return
    canvas=Image.new("RGB",(1440,len(cases)*310),"#171c26")
    draw=ImageDraw.Draw(canvas)
    font=ImageFont.load_default(size=16)
    with (INDEX/"previews.bin").open("rb") as stream:
        for n,(i,a,d) in enumerate(cases):
            clip,t=rows[i][:2]
            ts=[t-1,t,t+1]
            if "reference_s" in d:
                ts[0 if d["method"]=="after" else 2]=d["reference_s"][-1]
            for col,goal in enumerate(ts):
                j=min((k for k,r in enumerate(rows) if r[0]==clip),key=lambda k:abs(rows[k][1]-goal))
                _,actual,offset,length=rows[j]
                stream.seek(offset)
                im=Image.open(io.BytesIO(stream.read(length)))
                x,y=480*col,310*n
                canvas.paste(im,(x+(480-im.width)//2,y+(270-im.height)//2))
                role="TARGET" if col==1 else ("anchor" if goal in d.get("reference_s",[]) else "context")
                draw.text((x+8,y+278),f"{a['id']}  {clip}  {actual:.3f}s  {role}",font=font,fill="white")
    canvas.save(folder/"sequence.jpg",quality=92)

def finish():
    qs=read(QUESTIONS)
    old=read(BASE/"answers.json")
    if len(qs)!=24 or [a["id"] for a in old]!=[q["id"] for q in qs]:
        raise ValueError("Expected the saved Stage 3 run on all 24 public questions.")
    for name in ("uncached","cached"):
        print("Running",name,"in a fresh process...",flush=True)
        subprocess.run([sys.executable,__file__,name],check=True)
    u,c=[read(OUT/n/"metrics.json") for n in ("uncached","cached")]
    b,a=[read(OUT/n/"answers.json") for n in ("uncached","cached")]
    if not same(b,a) or any(u[k]!=c[k] for k in ("device","query_ids","revision","index_build","cutoff")):
        raise RuntimeError("Matched runs disagree. Do not submit until reviewed.")
    ev=read(OUT/"cached/evidence.json")
    audit=[dict(id=x["id"],stage3=x,final=y,evidence=z) for x,y,z in zip(old,a,ev)]
    save(OUT/"comparison.json",audit)
    # Preserve the original Stage 1 answers before publishing the new root file.
    root=Path("answers.json")
    archive=OUT/"previous_root.json"
    if root.exists() and not archive.exists():
        save(archive,read(root))
    save(root,a)
    m=c["index_build"]
    def fmt(x):
        return "NOT_FOUND" if x["status"]=="NOT_FOUND" else f"{x['video_id']} {x['time_s']:.3f}s"
    changes=[x["id"] for x,y in zip(old,a) if fmt(x)!=fmt(y)]
    speed=u["warm_median_ms"]/max(c["warm_median_ms"],1e-9)
    lines=["# Repeated video search | Checkpoint 4","",
       "## Evidence and ordering",
       "The Stage 3 gate and eight-view CLIP ranking choose the clip. For before/after clauses, split target and reference, smooth reference similarities within that clip and mask targets on the wrong side. For departure, use the end of the dominant episode. For rising, compare standing vs seated evidence on both sides of each candidate (1.5 s). Return the target time and its original full-query similarity.",
       "", "| Query | Frozen Stage 3 | Final | Estimated reference(s), seconds |","|---|---|---|---|"]
    for x,y,d in zip(old,a,ev):
        if d["method"] not in ("static","rejected") or x in old[-4:]:
            ref=", ".join(f"{t:.3f}" for t in d.get("reference_s",[])) or d["method"]
            lines.append(f"| {x['id']} | {fmt(x)} | {fmt(y)} | {ref} |")
    lines+=["", "Changed clip, time or status vs Stage 3: "+(", ".join(changes) or "none")+".",
      "Reference times are model estimates. Sequence evidence cannot verify identity, exact hand contact or travel direction. A misidentified reference can mask the correct target.",
      "", "## Matched repeated-search experiment",
      f"{c['device']}, CLIP ViT-B/16, {m['frames_processed']} frames at {m['fps']} Hz, {m['embeddings']} views encoded. Both arms reuse the same index. Recorded original build: {m['indexing_s']:.2f} s including image extraction, {m['total_s']:.2f} s with setup. Payload: {m['index_bytes']:,} bytes. Folder including logs: {c['index_folder_bytes']:,} bytes.",
      "", "| Text embedding cache | Cold (s) | Warm median (ms) | Warm p95 (ms) |","|---|---:|---:|---:|"]
    for label,r in [("Off",u),("On",c)]:
        lines.append(f"| {label} | {r['cold_s']:.3f} | {r['warm_median_ms']:.3f} | {r['warm_p95_ms']:.3f} |")
    lines+=["",f"Median ratio (off/on): {speed:.2f}x. All 24 clip, status and timestamp outputs matched across cache settings (score tolerance 1e-5). This checks equivalence, not retrieval accuracy.",
      "Each arm starts in a fresh Python process. Cold measures script entry through the first answer including imports, model and index loading. OS disk cache may persist. Clear text cache, warm up on 24 queries, then time 3 passes individually (72 samples per arm). Synchronize CUDA at timing boundaries. Include text extraction on misses, ranking, temporal logic and verification. Exclude report and image export. A 256-batch LRU reuses only text vectors, never answers. Unseen prompts still require encoding.",
      "", "## Two observed failures",
      "- Q13: V4 25.767 s in the frozen run shows the person already upright. Manual review places rising around 14–15 s. The new transition score favors changing posture. A new timestamp still needs visual verification.",
      "- Q19: V4 51.767 s in the frozen run shows a similar table scene. The observed exchange was around 1–2 s. No explicit order clause triggers here, so the static interaction remains a limitation.",
      "", "## AI decision",
      "I kept the agent's caching idea with an equivalence check. I changed the proposed transition weighting after a synthetic postural test selected the first standing sample instead of the midpoint. The corrected test selects the midpoint. No timestamp labels feed retrieval."]
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    note=f"Answered all 24 queries using ordered frame evidence and CLIP retrieval. Matched runs with 72 timed queries per arm measured median latency of {u['warm_median_ms']:.2f} ms uncached and {c['warm_median_ms']:.2f} ms cached. Cache settings preserved all decisions and timestamps. See stage4/REPORT.md for p95, cold starts and limitations."
    (OUT/"portal_notes.txt").write_text(note,encoding="utf-8")
    print(note)
    print("Review stage4/cached/sequence.jpg and stage4/REPORT.md before committing.")

if __name__=="__main__":
    if len(sys.argv)==2 and sys.argv[1] in ("cached","uncached"):
        benchmark(sys.argv[1])
    else:
        subprocess.run([sys.executable,"-m","unittest","-v"],check=True)
        finish()
