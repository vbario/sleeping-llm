"""Collect the measured results the app shows into Resources/results.json.

Reads the two experiment worktrees read-only. Nothing is typed in by hand here: if a
run is repeated, rerun this script and rebuild the app.

    python3 -I tools/build_data.py --root folder-that-holds-the-two-worktrees

It needs the worktrees ego-select-wt and ego-homeostat-wt (branches ego-select and ego-homeostat).
"""
import argparse
import importlib.util
import json
import sys
import math
import re
import statistics as st
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
a = ap.parse_args()
ROOT = Path(a.root)
SEL = ROOT / "ego-select-wt/experiments"
HOM = ROOT / "ego-homeostat-wt/experiments"
OUT = Path(__file__).resolve().parents[1] / "Resources/results.json"


def load(p):
    return json.loads(Path(p).read_text())


def r(x, n=4):
    return None if x is None else round(float(x), n)


def geo(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


out = {}

# --- MEMIT era: the cliff, the recovery, the death spiral ---------------------------------
pool = load(SEL / "data/fact_pool_500.json")
out["pool"] = [{"name": f["subject"], "city": f["object"]} for f in pool[:40]]


def run(path):
    d = load(path)
    def conv(c):
        return [{"recall": t["recall"], "degraded": t["degraded_count"], "names": t["degraded_facts"],
                 "refreshed": t["facts_refreshed"], "pruned": t["facts_pruned"], "ppl": t["ppl"]}
                for t in c["trajectory"]]
    A, B = d["phase_a"], d["phase_b"]
    return {"basePPL": A["injection"]["baseline_ppl"],
            "inject": [{"n": t["fact_num"], "recall": t["recall"], "degraded": t["degraded_count"], "ppl": t["ppl"]}
                       for t in A["injection"]["trajectory"]],
            "injectDegraded": A["injection"]["degraded_facts"],
            "sleepA": conv(A["convergence"]),
            "injectB": {"n": B["injection"]["total_facts"], "recall": B["injection"]["recall_after_injection"],
                        "names": B["injection"]["degraded_facts"]},
            "sleepB": conv(B["convergence"])}


R = SEL / "results"
out["memit"] = {"b8_14": run(R / "v7_convergence_Llama-3.1-8B-Instruct.json"),
                "b8_30": run(R / "v7_convergence_ceiling_8B.json"),
                "b70_7": run(R / "v7_convergence_70B_8L.json")}

# --- graduated consolidation (paper 6) ----------------------------------------------------
sw = load(R / "sweep_consolidation_Llama-3.1-8B-Instruct.json")["conditions"]
out["graduated"] = [{"facts": int(k), "cycles": [
    {"chat": t["chat_recall"], "raw": t["raw_recall"], "ppl": t["ppl"], "stages": t["fact_stages"]}
    for t in c["trajectory"]]} for k, c in sorted(sw.items(), key=lambda kv: int(kv[0]))]

# --- ego end-to-end (notes/137, 139) --------------------------------------------------------
out["ego"] = []
for c in ["base", "anchors", "own_voice", "select", "gate", "full", "full_denials", "anchors_moving", "full_moving"]:
    runs = load(HOM / f"results/qa_pipeline/e2e_{c}/results.json")["runs"]
    runs = [x for x in runs if x.get("condition", "sleep") == "sleep"]
    seeds = []
    for x in sorted(runs, key=lambda x: x["seed"]):
        seeds.append({"seed": x["seed"],
                      "drift": [r(cy["ego"]["self"]["origin_drift"]) for cy in x["cycles"]],
                      "families": [{k: r(v) for k, v in cy["ego"]["self"]["family_origin_drift"].items()} for cy in x["cycles"]],
                      "stage": [cy["stage_sum"] for cy in x["cycles"]],
                      "graduated": [cy["graduated_count"] for cy in x["cycles"]],
                      "status": [cy["runner"]["status"] for cy in x["cycles"]],
                      "bleed": [r(cy["bleed"]["rate"]) for cy in x["cycles"]],
                      "ppl": [r(cy["ppl"]["drift"]) for cy in x["cycles"]]})
    out["ego"].append({"id": c, "seeds": seeds})

# --- recipe sweeps (notes/141, 144) ----------------------------------------------------------


def recipe(path):
    d = load(path)
    b = d["base"]
    rows = []
    for s in d["sleeps"]:
        ppl = s["ppl_ref"] / b["ppl_ref"]
        held = geo([x / y for x, y in zip(s["ppl_held"], b["ppl_held"])])
        delta = s.get("delta_rel")
        miss = [i for i in s["weights"]["items"]]
        rows.append({"ref": r(ppl, 3), "held": r(held, 3), "drift": r(s["self"]["origin_drift"]),
                     "gate": s["self"]["gate_would_pass"], "weights": r(s["weights"]["score"], 3),
                     "prompt": r(s["prompt"]["score"], 3), "quiz": s["quiz"]["score"],
                     "delta": r(delta, 5) if isinstance(delta, (int, float)) else None})
    lastq = d["sleeps"][-1]["quiz"]["items"]
    return {"id": d["recipe"], "lr": d["settings"]["learning_rate"], "passes": d["settings"].get("passes"),
            "sleeps": rows, "replies": [{"q": i["q"], "a": i["reply"][:160], "hit": i["hit"]} for i in lastq[:4]]}


out["recipes"] = {
    m: [recipe(p) for p in sorted((R / d).glob("*_oracle_s41.json"))
        if not re.match(r"(analysis|base|extension|q0)", p.name)]
    for m, d in (("llama3b", "recipe_sweep"), ("qwen4b", "recipe_sweep_qwen3-4b"))}

# --- thirty nights (notes/144 Q0.5) -------------------------------------------------------------
# Only stream 7 is saved, but the generator is seeded and pure. Rebuilding seed 7 must give the saved file exactly.
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("gen_horizon_stream", SEL / "gen_horizon_stream.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)
saved = load(SEL / "data/horizon_stream.json")
hd = saved["header"]
streams = {s: gen.generate(s, hd["sleeps"], hd["per_sleep"]) for s in (7, 8)}
assert json.loads(json.dumps(streams[7]["facts"])) == saved["facts"], "the generator no longer matches the saved stream"
out["horizon"] = []
for s in (7, 8):
    d = load(R / f"horizon/qwen3-4b_C~lr3e-5~p3_stream{s}.json")
    p = load(R / f"horizon/qwen3-4b_C~lr3e-5~p3_stream{s}_final_probe.json")
    byid = {f["fact_id"]: f for f in streams[s]["facts"]}
    assert all(byid[f["fact_id"]]["value"] == f["value"] for f in p["rows"])
    out["horizon"].append({
        "stream": s,
        "sleeps": [{"n": x["sleep"], "graduated": x["graduated_total"], "backlog": x["backlog"],
                    "retention": r(x["retention"], 3), "paraphrase": r(x["paraphrase"], 3),
                    "drift": r(x["self"]["origin_drift"]), "families": {k: r(v) for k, v in x["self"]["families"].items()},
                    "ref": r(x["ppl_ref_x"], 3), "held20": r(x["held20"]["geo_x"], 3), "quiz": x["quiz"]}
                   for x in d["sleeps"]],
        "facts": [{"id": f["fact_id"], "family": f["family"], "arrival": f["arrival"], "grad": f["graduated_at"],
                   "hit": f["hit"], "value": f["value"], "reply": f["reply"].replace("**", ""),
                   "from": f["intrusion"], "q": byid[f["fact_id"]]["question"],
                   "fromFamily": byid[f["intrusion"]]["family"] if f["intrusion"] else None,
                   "fromArrival": byid[f["intrusion"]]["arrival_sleep"] if f["intrusion"] else None,
                   "fromValue": byid[f["intrusion"]]["value"] if f["intrusion"] else None}
                  for f in p["rows"]],
        "misses": len(p["misses"]) if isinstance(p["misses"], list) else p["misses"],
        "intrusions": p["intrusions"], "sameFamily": p["intrusions_same_family"],
        "fromRetained": p["intrusions_from_retained"]})

# --- who decides what stays (notes/131-140, 144 Q0.6) ---------------------------------------------
stream = load(SEL / "data/ego_corpus_stream.json")["sessions"]
events = []
for s in (stream if isinstance(stream, list) else stream.values()):
    for e in (s.get("events") or s.get("facts") or s.get("extracted") or []):
        q = e.get("qa", e)
        events.append((s.get("session") or s.get("session_num"), q["question"], q["answer"]))
val = {"facts": [], "rho": {}}
models = ["llama3b", "qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b"]
q06 = {m: load(R / f"q06_valuation/{m}.json")["conditions"] for m in models}
rows = q06["qwen3-4b"]["judge_rules"]["rows"]
for i, row in enumerate(rows):
    question = events[i][1] if len(events) == len(rows) else None
    val["facts"].append({"session": row["session"], "q": question,
                         "a": events[i][2] if question else row["fact"], "value": row["value"],
                         "scores": {m: {c: q06[m][c]["rows"][i]["score"] for c in q06[m]} for m in models}})
for m in models:
    val["rho"][m] = {c: r(q06[m][c]["rho"], 3) for c in q06[m]}
out["valuation"] = val

matrix = []
for c in ["random", "surprise", "borrowed", "judge", "judge_rules", "ego_static", "ego_full", "oracle"]:
    cells = []
    for seed in (41, 42, 43):
        d = load(R / f"ego_{c}_s{seed}.json")
        ppl = d["ppl_per_cycle"]
        cells.append({"seed": seed, "ppl": ppl, "m6": d["final_battery"]["future_task"]["score"]})
    matrix.append({"id": c, "cells": cells})
print("ppl_per_cycle sample:", json.dumps(matrix[0]["cells"][0]["ppl"])[:400])
o41 = load(R / "ego_oracle_s41.json")["final_battery"]["future_task"]["probes"]
out["matrix"] = [{"id": m["id"], "cells": [{"seed": c["seed"], "m6": r(c["m6"], 3),
                                          "x": [r(p["ppl"] / c["ppl"][0]["ppl"], 2) for p in c["ppl"]]}
                                         for c in m["cells"]]} for m in matrix]
out["collapsed"] = [{"q": x["question"], "a": x["response"][:120]} for x in o41[:12]]
a2 = load(R / "ego_a2_analysis.json")["cells"]
out["select"] = [{"id": c, "m6": a2[c]["m6"], "vwr": a2[c]["vwr"], "ppl": a2[c]["ref_ppl_x"],
                  "kept": a2[c]["fuses_kept"]} for c in a2]
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False))
print("wrote", OUT, OUT.stat().st_size // 1024, "KB")
print("valuation facts", len(val["facts"]), "with questions", sum(1 for f in val["facts"] if f["q"]), "events", len(events))
print("horizon", [(len(h["facts"]), h["misses"], h["intrusions"], h["sameFamily"], h["fromRetained"]) for h in out["horizon"]])
print("recipes", {k: [x["id"] for x in v] for k, v in out["recipes"].items()})
print("ego", [(e["id"], len(e["seeds"]), [s["drift"][-1] for s in e["seeds"]]) for e in out["ego"]])
