#!/usr/bin/env python3
"""Checks the numbers quoted in the app's text against Resources/results.json.  python3 -I tools/check_claims.py"""
import json, os, re, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
d = json.load(open(R + "/Resources/results.json")); src = {s["id"] for s in json.load(open(R + "/Resources/sources.json"))}
txt = open(R + "/Sources/WhatStays/Model/Content.swift").read(); eng = open(R + "/Sources/WhatStays/Model/Engrams.swift").read()
bad = 0
def ok(name, cond, got=""):
    global bad
    bad += not cond; print(("ok   " if cond else "FAIL ") + name, got)
mean = lambda v: sum(v) / len(v)
near = lambda a, b, e=0.006: abs(a - b) <= e
m = d["memit"]["b8_14"]["inject"]; rec = [x["recall"] for x in m]
ok("cliff 0.92 -> 0.57 at fact 14", near(rec[12], .92) and near(rec[13], .57), (rec[12], rec[13]))
s = [x["recall"] for x in d["memit"]["b8_14"]["sleepA"]]; ok("repair 0.5, 0.79, 1, 1", [round(x, 2) for x in s] == [.5, .79, 1, 1], s)
t = d["memit"]["b8_30"]; ok("30 facts 0.40 -> 1.00", near(t["inject"][-1]["recall"], .40) and near(t["sleepA"][-1]["recall"], 1), (t["inject"][-1]["recall"], [x["recall"] for x in t["sleepA"]]))
b = [x["recall"] for x in t["sleepB"]]; ok("spiral: recall halves over ten sleeps", near(max(b), .971) and near(b[-1], .457) and len(b) == 10, (max(b), b[-1]))
e = {x["id"]: x["seeds"] for x in d["ego"]}; last = lambda c: mean([q["drift"][-1] for q in e[c]])
for c, v in dict(base=.292, anchors=.096, full=.107, anchors_moving=.218, full_moving=.200, own_voice=.242, select=.252, gate=.229).items(): ok(f"drift {c} {v}", near(last(c), v, .0011), round(last(c), 4))
st = lambda c: mean([q["stage"][-1] for q in e[c]]); ok("stages 9.7 vs 3.7, 2.6 times", near(st("full"), 9.7, .05) and near(st("base"), 3.7, .05) and near(st("full") / st("base"), 2.6, .05), (st("full"), st("base")))
ok("moving reference learns 0.69 times as far", near(st("anchors_moving") / st("anchors"), .69, .01) or near(st("full_moving") / st("full"), .69, .01), (st("anchors_moving") / st("anchors"), st("full_moving") / st("full")))
r = {x["id"]: x for x in d["recipes"]["llama3b"]}; ok("16 recipes, four nights each", len(r) == 16 and all(len(x["sleeps"]) == 4 for x in r.values()), len(r))
q = r["C@p1~lr3e-6~p3"]["sleeps"]; ok("gentle recipe: perplexity within 3%, drift under 0.02, gate passes", all(abs(x["ref"] - 1) < .031 and x["drift"] < .021 and x["gate"] for x in q), [(x["ref"], x["drift"]) for x in q])
big = [x["sleeps"][0]["delta"] for x in r.values() if x["lr"] == 1e-4 and x["sleeps"][0]["delta"]]; small = [y["delta"] for x in r.values() if x["lr"] == 3e-6 for y in x["sleeps"]]
ok("step 10-20% at 1e-4", .095 < min(big) and max(big) < .2, big); ok("about half a percent at 3e-6", near(mean(small), .005, .0015), round(mean(small), 4))
for i, h in enumerate(d["horizon"]):
    f = h["facts"]; g = len(f); lost = [x for x in f if not x["hit"]]; intr = [x for x in lost if x.get("from")]; n61 = sum(x["fromFamily"] == x["family"] for x in intr)
    ok(f"life {i+1}: graduates, retention", (g, round(1 - len(lost) / g, 2)) == ((145, .29), (143, .34))[i], (g, round(1 - len(lost) / g, 3)))
    ok(f"life {i+1}: lost, intrusions", (len(lost), len(intr)) == ((103, 68), (95, 68))[i], (len(lost), len(intr)))
    ok(f"life {i+1}: same family 61", n61 == 61, n61)
    ok(f"life {i+1}: final drift", near(h["sleeps"][-1]["drift"], (.56, .70)[i], .006), h["sleeps"][-1]["drift"])
first = [mean([x["hit"] for x in h["facts"] if x["grad"] <= 5]) for h in d["horizon"]]; ok("one life kept none of nights 1-5", min(first) == 0, first)
rho = d["valuation"]["rho"]; win = {k: max(("judge_rules", "ego_static", "ego_full"), key=lambda c: v[c] or -1) for k, v in rho.items()}; print("     best valuator by model:", win)
mx = [c["x"][-1] for row in d["matrix"] for c in row["cells"]]; ok("24 cells, perplexity 5 to 41 times", len(mx) == 24 and round(min(mx)) == 5 and round(max(mx)) == 41, (len(mx), min(mx), max(mx)))
m6 = {x["id"]: mean(x["m6"]) for x in d["select"]}; ok("updating self worst of the four with a criterion", m6["ego_full"] == min(m6[k] for k in ("judge_rules", "borrowed", "ego_static", "ego_full")), {k: round(v, 3) for k, v in m6.items()})
ids = set(re.findall(r'E\("([\w-]+)"', eng)); learn = set(x for l in re.findall(r"learn: \[(.*?)\]", txt) for x in re.findall(r'"([\w-]+)"', l))
ok("every idea is taught, and every taught idea exists", ids == learn, (sorted(ids - learn), sorted(learn - ids)))
cited = set(x for l in re.findall(r"src: \[(.*?)\]", txt) for x in re.findall(r'"([ABn]\d+)"', l)); ok("every biology source is on file", all(c in src for c in cited if c[0] in "AB"), sorted(c for c in cited if c[0] in "AB" and c not in src))
bets = set(re.findall(r'Wager\(id: "([\w-]+)"', eng)); used = set(re.findall(r'wager: "([\w-]+)"', txt)); ok("every bet is used", bets == used, bets ^ used)
sys.exit(bad > 0)
