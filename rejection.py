"""Query-independent rejection. No evaluation IDs or labels enter inference."""
import io
import numpy as np
from PIL import Image
from views import score_views

def diverse(scores, rows, limit=3, gap=2.0):
    chosen = []
    for j in np.argsort(-scores, kind="stable"):
        if all(rows[i][0]!=rows[j][0] or abs(rows[i][1]-rows[j][1])>=gap for i in chosen):
            chosen.append(int(j))
            if len(chosen)==limit:
                break
    return chosen

def evidence(q, vector, matrix, rows, mode, root, verifier):
    s = score_views(matrix, vector, mode)
    indices = diverse(s, rows)
    images = []
    with (root/"previews.bin").open("rb") as file:
        for i in indices:
            offset, size = rows[i][2:]
            file.seek(offset)
            images.append(Image.open(io.BytesIO(file.read(size))).convert("RGB"))
    logits = verifier.scores(q["text"], images)
    return dict(id=q["id"], clip=float(s.max()), z=float((s.max()-s.mean())/(s.std()+1e-8)),
                itm=max(logits), candidates=[
                    dict(index=i, video_id=rows[i][0], time_s=round(rows[i][1],6),
                         score=float(s[i]), itm=l) for i,l in zip(indices,logits)])

def decide(record, threshold):
    for c in record["candidates"]:
        if c["itm"]>=threshold:
            return c["index"], dict(id=record["id"], status="FOUND",video_id=c["video_id"],
                                    time_s=c["time_s"], score=c["score"])
    return record["candidates"][0]["index"], dict(id=record["id"],status="NOT_FOUND")
