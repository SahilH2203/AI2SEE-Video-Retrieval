"""Text-only clause splitting and ordered retrieval on timestamped CLIP features."""
import re
from functools import lru_cache
import numpy as np
from views import score_views
from contrast import measure, choose

class TextCache:
    """Cache exact text batches, preserving padding and floating-point behavior."""
    def __init__(self, encoder, enabled):
        self._encode = lru_cache(maxsize=256 if enabled else 0)(
            lambda batch: encoder.encode(text=list(batch)))

    def encode(self, text):
        return self._encode(tuple(text))

    def stats(self):
        return self._encode.cache_info()._asdict()

def parse(text):
    clean = re.sub(r"^(?:show|find|locate)(?: me)?\s+", "", text.lower().strip()).strip(".?! ")
    lead = re.fullmatch(r"(before|after)\s+(.+?),\s*(.+)",clean)
    if lead:
        order, ref, target = lead.groups()
        target = re.sub(r"^(show|find|locate)( me)?\s+", "",target)
    else:
        mid = re.fullmatch(r"(.+?)\s+(before|after)\s+(.+)",clean)
        if not mid:
            return None
        target, order, ref = mid.groups()
    target = target.strip(" ,")
    if not target or not ref:
        return None
    gone = bool(re.search(r"\b(?:is|are|has|have) (?:gone|left|disappeared)$",ref))
    ref = re.sub(r"\s+(?:(?:is|are|has|have) (?:gone|left|disappeared)|appears?|arrives?)$","",ref)
    dest = re.search(r"\btowards? (.+)$",target)
    if dest:
        ref = re.sub(r"(?:has )?arrived there$", "at "+dest.group(1),ref)
    if re.match(r"\w+ing\b",ref):
        ref = "a person "+ref
    refs = ref.split(" and ") if gone else [ref]
    return order, target, refs, gone

def normalize(x):
    return (x-x.min())/max(float(np.ptp(x)),1e-7)

def smooth(x):
    return np.convolve(np.pad(x,1,mode="edge"),[.2,.6,.2],mode="valid")

def ordered(times, target, references, order, gone=False):
    """Use same-clip evidence. Return an actual target sample, never an anchor."""
    times = np.asarray(times)
    valid = np.ones(len(times),dtype=bool)
    anchors = []
    for signal in references:
        if np.ptp(signal)<1e-6:
            return None
        strength = normalize(smooth(signal))
        # First strong evidence for arrival. For departure use the end of the
        # dominant episode. A later weak recurrence should not mask the event.
        peak = int(strength.argmax())
        anchor = peak
        if gone:
            while anchor+1<len(times) and strength[anchor+1]>.60:
                anchor += 1
        elif order=="after":
            while anchor>0 and strength[anchor-1]>.80:
                anchor -= 1
        anchors.append(anchor)
        valid &= times>times[anchor] if order=="after" else times<times[anchor]
    if not valid.any():
        return None
    return int(np.argmax(np.where(valid,target,-np.inf))),anchors

def rise(times, base, seated, standing):
    """Favor transitions with seated evidence before and upright evidence after."""
    delta = standing-seated
    left = np.searchsorted(times,times-1.5)
    right = np.searchsorted(times,times+1.5,side="right")
    mid = np.arange(len(times))
    c = np.r_[0.,np.cumsum(delta,dtype=float)]
    gain = (c[right]-c[mid+1])/np.maximum(1,right-mid-1)-(c[mid]-c[left])/np.maximum(1,mid-left)
    good = (left<mid)&(right>mid+1)&(gain>0)
    if not good.any():
        return int(base.argmax())
    return int(np.argmax(np.where(good,.20*normalize(base)+.80*normalize(np.maximum(0,gain)),-np.inf)))

class Engine:
    def __init__(self, encoder, matrix, rows, cutoff, cache=True):
        self.text = TextCache(encoder,cache)
        self.matrix,self.rows,self.cutoff = matrix,rows,cutoff
        self.mode = "selected" if matrix.ndim==3 else "center"
        by_clip = {}
        for i,row in enumerate(rows):
            by_clip.setdefault(row[0],[]).append(i)
        self.clips = {k:np.asarray(sorted(v,key=lambda i:rows[i][1])) for k,v in by_clip.items()}

    def query(self,q):
        text = q["text"]
        vec = self.text.encode([text])[0]
        record = measure(q,vec,self.matrix,self.rows,self.mode,self.text)
        i,answer = choose(record,self.cutoff)
        info = dict(id=q["id"],support=record["support"],method="static")
        if answer["status"]=="NOT_FOUND":
            info["method"]="rejected"
            return i,answer,info
        plan = parse(text)
        change = re.search(r"\b(?:getting up|standing up|rising)\b",text,re.I)
        if plan is None and change is None:
            return i,answer,info
        # Keep the selected clip and gate fixed. Only localize inside this clip.
        ids = self.clips[self.rows[i][0]]
        times = np.array([self.rows[j][1] for j in ids])
        block = self.matrix[ids]
        def sim(v):
            return score_views(block,v,self.mode)
        base=sim(vec)
        info.update(video_id=answer["video_id"],original_s=answer["time_s"])
        if plan:
            order,target,refs,gone=plan
            prompts=[target]+refs
            if "upright" in target:
                prompts.append(target.replace("upright again","standing").replace("upright","standing"))
            scores=[sim(v) for v in self.text.encode(prompts)]
            target_sim=(scores[0]+scores[-1])/2 if len(prompts)>1+len(refs) else scores[0]
            refs_sim=scores[1:1+len(refs)]
            objective=.65*normalize(target_sim)+.35*normalize(base)
            # Distinguish an earlier posture from its subsequent state.
            if re.search(r"\b(upright|again|standing)\b",target):
                objective -= .4*normalize(smooth(refs_sim[0]))
            match=ordered(times,objective,refs_sim,order,gone)
            if match is None:
                info["method"]="no_ordered_pair"
                return i,dict(id=q["id"],status="NOT_FOUND"),info
            j,anchors=match
            info.update(method=order,target=target,references=refs,
                        reference_s=[float(times[k]) for k in anchors])
        else:
            prefix=re.sub(r"^(find|show|locate) ","",text[:change.start()].strip(),flags=re.I)
            context=re.sub(r"^\s*from\b","",text[change.end():],flags=re.I)
            a,b=self.text.encode([prefix+" sitting on "+context.strip(),prefix+" standing near "+context.strip()])
            j=rise(times,base,sim(a),sim(b))
            info.update(method="rise",window_s=1.5)
        i=int(ids[j])
        answer.update(time_s=round(float(times[j]),6),score=float(base[j]))
        info["target_s"]=answer["time_s"]
        return i,answer,info
