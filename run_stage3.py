"""Calibration + held-out assessment. The CLI never reads labels."""
import sys, subprocess
from pathlib import Path
from main import read, save
from rejection import decide

def fit(rows, labels, feature):
    # Only scores for the frozen six calibration queries enter threshold selection.
    values = sorted(set(rows[k][feature] for k in labels))
    cuts = [values[0]-1e-6]+[(a+b)/2 for a,b in zip(values,values[1:])]
    def objective(t):
        good = [k for k in labels if labels[k]]
        bad = [k for k in labels if not labels[k]]
        recall = sum(rows[k][feature]>=t for k in good)/len(good)
        specificity = sum(rows[k][feature]<t for k in bad)/len(bad)
        return ((recall+specificity)/2 if recall>=.75 else -1, recall, -t)
    return max(cuts,key=objective)

def report(labels, accepted):
    positive = [k for k in labels if labels[k]]
    negative = [k for k in labels if not labels[k]]
    lost = [k for k in positive if not accepted[k]]
    rejected = [k for k in negative if not accepted[k]]
    tp,tn = len(positive)-len(lost),len(rejected)
    fp,fn = len(negative)-tn,len(lost)
    return dict(TP=tp,TN=tn,FP=fp,FN=fn,false_matches_rejected=rejected,
                genuine_lost=lost,false_matches_remaining=[k for k in negative if accepted[k]],
                recall=tp/len(positive),specificity=tn/len(negative),
                precision=tp/(tp+fp) if tp+fp else None,
                balanced_accuracy=(tp/len(positive)+tn/len(negative))/2)

def run():
    base = Path("stage3")
    index = Path("index/stage2_multi")
    out = base/"improved"
    queries = read(Path("queries_all_20.json"))
    baseline = read(base/"baseline/answers.json")
    labels = read(Path("labels_stage3.json"))
    cal, test = labels["calibration"], labels["held_out"]
    all_ids = [q["id"] for q in queries]
    if (set(cal)&set(test) or set(all_ids)!=set(cal)|set(test) or
        len(all_ids)!=len(set(all_ids)) or [a["id"] for a in baseline]!=all_ids):
        raise ValueError("Check the frozen baseline, combined questions and label split")
    def search(path, destination, policy):
        subprocess.run([sys.executable,"main.py","search","--index",str(index),
                        "--queries",str(path),"--out",str(destination/"answers.json"),
                        "--policy",policy],check=True)
        return {r["id"]:r for r in read(destination/"results/diagnostics.json")}
    qs = base/"calibration/queries.json"
    save(qs,[q for q in queries if q["id"] in cal])
    subset = search(qs,qs.parent,"raw")
    thresholds = {f:fit(subset,cal,f) for f in ("clip","z","itm")}
    save(Path(__file__).with_name("rejection_config.json"), thresholds)
    print("Frozen thresholds",thresholds,flush=True)
    records = search(Path("queries_all_20.json"),out,"calibrated")
    answers = read(out/"answers.json")
    if answers != [decide(records[k],thresholds["itm"])[1] for k in all_ids]:
        raise RuntimeError("Decision replay failed")
    methods = {"baseline":{a["id"]:a["status"]=="FOUND" for a in baseline}}
    for f,t in thresholds.items():
        methods[f]={k:r[f]>=t for k,r in records.items()}
    results = {split:{m:report(group,keep) for m,keep in methods.items()}
               for split,group in [("calibration",cal),("held_out",test),("all",{**cal,**test})]}
    results["changed_frames"]=[a["id"] for a,b in zip(answers,baseline)
        if a["status"]=="FOUND" and (a["video_id"],a["time_s"])!=(b["video_id"],b["time_s"])]
    audit = []
    for a,b in zip(answers,baseline):
        k=a["id"]
        present=labels["calibration"].get(k, test.get(k))
        audit.append(dict(id=k, split="calibration" if k in cal else "held_out",
                          present=present, baseline=b, updated=a,
                          decision=("TP" if present else "FP") if a["status"]=="FOUND"
                                   else ("FN" if present else "TN"),
                          frame_changed=k in results["changed_frames"]))
    save(base/"comparison.json",audit)
    save(base/"evaluation.json",results)
    for split in ("calibration","held_out","all"):
        print(split,results[split]["itm"])
    print("Verified all decisions. Review changed frames:",results["changed_frames"])

if __name__=="__main__":
    run()
