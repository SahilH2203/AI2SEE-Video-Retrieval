"""Check whether the strongest scene match also supports the requested details."""
import re
import numpy as np
from rejection import diverse
from views import score_views

COLORS = "black white gray brown blue green purple red yellow pink orange".split()
BOUNDARY = re.compile(r"\s+(?:at|in|on|into|by|beside|with|from|near|next|behind|under|between|across|past|to|toward|around|of|over|wearing|holding|carrying|\w+ing)\s+")
def phrase(s):
    s = re.sub(r"^(?:a|an|the)\s+", "", s.strip(" .?!"))
    return BOUNDARY.split(s, maxsplit=1)[0].strip(" ,.")

def probes(text):
    clean = re.sub(r"^(?:show|locate|find)(?: me)?\s+", "", text.lower().strip())
    parts = [phrase(clean)]
    for tail in re.split(r"\b(?:wearing|holding|carrying)\s+", clean)[1:]:
        parts.append(phrase(tail))
    parts = [p for p in dict.fromkeys(parts) if p and p not in {"someone","somebody","person","people"}][:2]
    # Compare color variants of the same noun phrase in the same candidate frame.
    prompts, groups = [], []
    for p in parts:
        base = len(prompts)
        prompts.append("a photo of "+p)
        color = re.search(r"\b("+"|".join(COLORS)+r")\b",p)
        if color and not re.search(r"\b(?:and|or)\b",p):
            for c in COLORS:
                if c != color.group():
                    prompts.append("a photo of "+p[:color.start()]+c+p[color.end():])
        groups.append((p,base,len(prompts)))
    return prompts, groups

def measure(q, vector, matrix, rows, mode, enc):
    scores = score_views(matrix,vector,mode)
    ids = diverse(scores,rows)
    prompts,groups = probes(q["text"])
    checks = [[] for _ in ids]
    if prompts:
        embeddings = enc.encode(text=prompts)
        for phrase_text, start, stop in groups:
            subject = score_views(matrix,embeddings[start],mode)
            best = float(subject.max())
            alt = [score_views(matrix[ids],v,mode) for v in embeddings[start+1:stop]]
            for k,i in enumerate(ids):
                delta = best - float(subject[i])
                gap,other = 0.,None
                if alt:
                    j = int(np.argmax([x[k] for x in alt]))
                    gap = max(0.,float(alt[j][k])-float(subject[i]))
                    if gap:
                        other = prompts[start+1+j]
                checks[k].append(dict(phrase=phrase_text,archive_gap=delta,
                                      color_gap=gap,alternative=other))
    options=[]
    for i,detail in zip(ids,checks):
        penalty=max((max(d["archive_gap"],2*d["color_gap"]) for d in detail),default=0.)
        options.append(dict(index=i, video_id=rows[i][0],time_s=round(rows[i][1],6),
                            score=float(scores[i]), support=float(scores[i])-penalty, checks=detail))
    return dict(id=q["id"],support=max(c["support"] for c in options),candidates=options)

def choose(record, threshold):
    # Evidence decides archive presence. Preserve the original top-1 localization.
    winner = record["candidates"][0]
    if max(c["support"] for c in record["candidates"]) < threshold:
        return winner["index"], dict(id=record["id"],status="NOT_FOUND")
    return winner["index"], dict(id=record["id"],status="FOUND",video_id=winner["video_id"],
                                 time_s=winner["time_s"],score=winner["score"])
