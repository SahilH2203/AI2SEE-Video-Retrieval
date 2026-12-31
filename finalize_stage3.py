"""Offline experiment. Run from the repository root with the Stage 2 index."""
import os
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
from pathlib import Path
import subprocess,sys
from argparse import Namespace
from main import read,save,search
from run_stage3 import fit,report
from contrast import choose

def run():
    base=Path("stage3")
    out=base/"final"
    questions=read(Path("queries_all_20.json"))
    labels=read(Path("labels_stage3.json"))
    cal,test=labels["calibration"],labels["held_out"]
    truth={**cal,**test}
    ids=[q["id"] for q in questions]
    before=read(base/"baseline/answers.json")
    old=read(base/"improved/answers.json")
    if (set(cal)&set(test) or set(ids)!=set(truth) or len(ids)!=len(truth)
        or any([a["id"] for a in arr]!=ids for arr in [before,old])):
        raise ValueError("Combined questions, labels and both saved runs must agree.")
    def execute(qs,folder,policy):
        search(Namespace(index=Path("index/stage2_multi"),queries=qs,
                         out=folder/"answers.json",policy=policy))
        return {x["id"]:x for x in read(folder/"results/diagnostics.json")}
    subset=base/"contrast_calibration/queries.json"
    save(subset,[q for q in questions if q["id"] in cal])
    probe=execute(subset,subset.parent,"probe")
    t=fit(probe,cal,"support")
    save(Path(__file__).with_name("contrast_config.json"),dict(threshold=t,method="clip-phrase-v1"))
    results=execute(Path("queries_all_20.json"),out,"contrast")
    after=read(out/"answers.json")
    if after!=[choose(results[k],t)[1] for k in ids]:
        raise ValueError("Decision replay failed")
    for a in after:
        keys={"id","status"} if a["status"]=="NOT_FOUND" else {"id","status","video_id","time_s","score"}
        if set(a)!=keys: raise ValueError("Invalid output fields")
    methods={"baseline":before,"blip":old,"contrast":after}
    old_eval=read(base/"evaluation.json")
    evaluation={}
    for split,group in [("calibration",cal),("held_out",test),("all",truth)]:
        evaluation[split]={name:report(group,{a["id"]:a["status"]=="FOUND" for a in arr})
                           for name,arr in methods.items()}
        for name in ("clip","z"):
            evaluation[split][name]=old_eval[split][name]
    save(out/"evaluation.json",evaluation)
    audit=[]
    for b,v,a in zip(before,old,after):
        k=a["id"]
        changed=a["status"]=="FOUND" and (a["video_id"],a["time_s"])!=(b["video_id"],b["time_s"])
        audit.append(dict(id=k,split="calibration" if k in cal else "held_out",present=truth[k],
                          baseline=b,blip=v,final=a,changed_frame=changed))
    if any(row["changed_frame"] for row in audit):
        raise RuntimeError("An accepted timestamp changed. Compare the index and baseline before committing.")
    save(out/"comparison.json",audit)
    times=[read(base/name/"results/metrics.json")["warm_median_ms"] for name in ("baseline","improved","final")]
    def names(xs):return ", ".join(xs) or "none"
    lines=["# Stage 3 results","",f"Fitted support cutoff: {t:.8f}. All {len(ids)} decisions replayed successfully.",
           "", "Presence decisions only. Held-out rows were excluded from threshold fitting. The new heuristic was designed after earlier results were seen, so its comparison is exploratory.","",
           "| Split | Method | TP | TN | FP | FN | Balanced accuracy |","|---|---|---:|---:|---:|---:|---:|"]
    for split,data in evaluation.items():
        for name,x in data.items():
            lines.append(f"| {split} | {name} | {x['TP']} | {x['TN']} | {x['FP']} | {x['FN']} | {x['balanced_accuracy']:.1%} |")
    x=evaluation["all"]["contrast"]
    lines+=["",f"- False matches rejected: {names(x['false_matches_rejected'])}.",
            f"- Genuine requests lost: {names(x['genuine_lost'])}.",
            f"- False matches still accepted: {names(x['false_matches_remaining'])}.",
            f"- Accepted frames changed from baseline: {names([r['id'] for r in audit if r['changed_frame']])}.",
            f"- Median warm latency in milliseconds: baseline {times[0]:.2f}, BLIP {times[1]:.2f}, final {times[2]:.2f}.",
            "", "See [paired answers](comparison.json), [final sheet](results/contact_sheet.jpg) and [baseline sheet](../baseline/results/contact_sheet.jpg). A FOUND decision can still have the wrong timestamp. See [manual evidence notes](../../STAGE3.md)."]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    note=(f"Evaluated all {len(ids)} queries using a frozen baseline, BLIP and an exploratory CLIP phrase-consistency rule. "
          f"The final rule rejected {x['TN']} of {x['TN']+x['FP']} false matches and lost {x['FN']} of {x['FN']+x['TP']} genuine requests. "
          f"Threshold fitting used {len(cal)} queries. Results on the other {len(test)} are reported separately. Median warm latency was {times[2]:.2f} ms.")
    (out/"portal_notes.txt").write_text(note,encoding="utf-8")
    print(note)
    print("Stage 3 checks passed. Review stage3/final/REPORT.md and the final contact sheet.")

if __name__=="__main__":
    subprocess.run([sys.executable,"-m","unittest","-v"],check=True)
    run()
