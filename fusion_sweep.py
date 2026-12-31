"""Compare fixed Stage 2 blends using cached image embeddings only."""
import argparse
from pathlib import Path
import numpy as np
from main import Encoder, MODEL, read, save, sheet

WEIGHTS = {"current": (.35,.25,.40), "A": (.50,.50,0.),
           "B": (.60,.40,0.), "C": (.50,.30,.20)}

def evaluate(root, queries, out):
    meta = read(root/"model.json")
    rows = read(root/"frames.json")
    m = np.load(root/"vectors.npy", allow_pickle=False)
    if meta["model"] != MODEL or m.ndim != 3 or m.shape[:2] != (len(rows),8):
        raise ValueError("Expected the Stage 2 eight-view index")
    encoder = Encoder(meta["revision"])
    groups = {k: [] for k in WEIGHTS}
    report = []
    for q in queries:
        v = encoder.encode(text=[q["text"]])[0]
        sims = m @ v
        center, full, local = sims[:,0], sims[:,1], sims[:,2:].max(axis=1)
        item = {"id": q["id"]}
        for key,(a,b,c) in WEIGHTS.items():
            scores = a*center + b*full + c*local
            i = int(scores.argmax())
            clip,t = rows[i][:2]
            answer = dict(id=q["id"], status="FOUND", video_id=clip,
                          time_s=round(t,6), score=float(scores[i]))
            item[key] = dict(video_id=clip, time_s=answer["time_s"], score=answer["score"])
            groups[key].append((i,answer))
        report.append(item)
        print(q["id"], " | ".join(f"{key} {item[key]['video_id']} {item[key]['time_s']:.3f}s" for key in WEIGHTS))
    save(out/"summary.json",dict(weights_center_full_local=WEIGHTS, results=report))
    for key,hits in groups.items():
        save(out/key/"answers.json", [ans for _,ans in hits])
        sheet(out/key/"contact_sheet.jpg", hits, rows, root)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index",type=Path,default=Path("index/stage2_multi"))
    p.add_argument("--queries",type=Path,default=Path("queries_all.json"))
    p.add_argument("--out",type=Path,default=Path("stage2/sweep"))
    args = p.parse_args()
    evaluate(args.index,read(args.queries),args.out)
