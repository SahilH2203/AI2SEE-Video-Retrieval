"""Run from the repository root. Write only Stage 2 final outputs."""
from pathlib import Path
import subprocess
import sys
import math
from main import read

def check(folder, sweep):
    expected = read(sweep)["results"]
    answers = read(folder/"answers.json")
    comparison = read(folder/"comparison.json")
    if not len(expected)==len(answers)==len(comparison):
        raise ValueError("Result count mismatch")
    for a, e, r in zip(answers, expected, comparison):
        c = e["C"]
        if not (a["id"] == e["id"] == r["id"] and a["status"]=="FOUND"
                and a["video_id"] == c["video_id"] and abs(a["time_s"]-c["time_s"]) < 1e-5
                and math.isclose(a["score"], c["score"],abs_tol=1e-5)
                and r["selected"]["new_frame_rank"] == 1):
            raise ValueError(f"Review ranking difference for {e['id']} before committing")
    print(f"Verified {len(answers)} answers against configuration C.")

if __name__ == "__main__":
    folder = Path("stage2/final")
    sweep = Path("stage2/sweep/summary.json")
    subprocess.run([sys.executable,"-m","unittest","-v"],check=True)
    subprocess.run([sys.executable,"main.py","search","--index","index/stage2_multi",
                    "--queries","queries_all.json","--out",str(folder/"answers.json"),
                    "--policy","off","--baseline","stage2/baseline/answers.json"],check=True)
    check(folder,sweep)
