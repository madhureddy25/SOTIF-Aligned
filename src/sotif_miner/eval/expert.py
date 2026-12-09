"""Expert check of the SOTIF tags (and a shareable pack for a second blind reviewer).

The trigger cards tag each mined event with ISO 21448 / Euro NCAP vocabulary (triggering condition, kinematic hazard,
Euro NCAP 2026 scenario, primary road user). Those tags come from a VLM constrained to fixed lists plus rule checks,
never from a safety expert. This module samples cards at random, cuts each event's video, and builds a page on which an
expert tags the clip BLIND - the pipeline's tags are not shown - then scores agreement per field (share with a Wilson
interval, Cohen's kappa, the most common disagreements).

Only tags a person can judge from the video are asked. The functional insufficiency (missed detection, track loss,
...) and the causal layer describe the perception system's internals and need its detections, not just the video;
the ISO area (known / unknown) is a property of the corpus, not of one clip. Those stay unvalidated.
"""

from __future__ import annotations

import csv
import json
import random
import zipfile
from collections import Counter
from pathlib import Path

import yaml

from ..config import map_class
from ..schemas import KinematicHazard, TriggeringCondition
from ..taxonomy.cluster import ACTORS
from .review import cohen_kappa, cut_clip, ffmpeg_exe, wilson

FIELDS = ["triggering_condition", "kinematic_hazard", "euro_ncap", "actor"]
HAZARD = [("yes", "Yes - a hazardous event is visible"), ("no", "No - ordinary driving"), ("cant_tell", "Can't tell")]


def ncap_tags() -> list[str]:
    cat = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "sotif_catalog.yaml").read_text())
    return list(cat["euro_ncap_2026_tags"])


def vocab() -> dict[str, list[str]]:
    return {"triggering_condition": [e.value for e in TriggeringCondition],
            "kinematic_hazard": [e.value for e in KinematicHazard],
            "euro_ncap": ncap_tags(), "actor": ACTORS}


HINTS = {
    "triggering_condition": "Triggering condition (ISO 21448): the condition of the scene that set the event off or "
                            "made it hard to perceive. 'none' if nothing unusual.",
    "kinematic_hazard": "Kinematic hazard: the motion pattern of the conflict.",
    "euro_ncap": "Closest Euro NCAP 2026 test scenario ('none' if none fits).",
    "actor": "Primary road user in the event.",
}


def pipeline_tags(card: dict) -> dict:
    d = card.get("draft", {})
    actor = map_class("coco", (d.get("primary_actor_class") or "").lower())
    return {"triggering_condition": d.get("triggering_condition", ""), "kinematic_hazard": d.get("kinematic_hazard", ""),
            "euro_ncap": [t for t in d.get("euro_ncap_2026_tags", []) if t != "none"],
            "actor": actor if actor in ACTORS else "other"}


def sample_cards(cards_jsonl: Path, n: int = 50, seed: int = 0) -> list[dict]:
    """Simple random sample of diagnosed events (INCONCLUSIVE windows have no root cause and are left out)."""
    cards = [json.loads(x) for x in Path(cards_jsonl).read_text(encoding="utf-8").splitlines() if x.strip()]
    cards = [c for c in cards if c.get("attribution") != "INCONCLUSIVE" and c.get("draft")]
    rng = random.Random(seed)
    return rng.sample(cards, min(n, len(cards)))


def build_expert_sheet(cards_jsonl: Path, out: Path, n: int = 50, seed: int = 0, context_s: float = 1.0,
                       assignments: Path | None = None, progress=None) -> tuple[Path, Path]:
    """Cut each sampled event to <out>/expert_clips/NNN.mp4; write expert.html (blind) and expert_key.json."""
    picks = sample_cards(cards_jsonl, n, seed)
    if not picks:
        raise ValueError(f"no diagnosed cards in {cards_jsonl}")
    mode = json.loads(Path(assignments).read_text()) if assignments else {}
    exe = ffmpeg_exe()
    key, items = {}, []
    for i, c in enumerate(picks, 1):
        w = c["window"]
        s, e = w["start_frame"] / w["fps"], w["end_frame"] / w["fps"]
        cut_clip(c["source"], max(0.0, s - context_s), e + context_s, out / "expert_clips" / f"{i:03d}.mp4", exe=exe)
        items.append({"item": i, "src": f"expert_clips/{i:03d}.mp4"})
        key[i] = {"clip_id": c["clip_id"], "mode": mode.get(c["clip_id"], ""), "attribution": c.get("attribution"),
                  **pipeline_tags(c)}
        if progress:
            progress(i, len(picks))
    page = (PAGE.replace("__ITEMS__", json.dumps(items)).replace("__VOCAB__", json.dumps(vocab()))
            .replace("__HINTS__", json.dumps(HINTS)).replace("__HAZARD__", json.dumps(HAZARD))
            .replace("__TAG__", json.dumps(f"{out.name}-{seed}")))
    (out / "expert.html").write_text(page, encoding="utf-8")
    (out / "expert_key.json").write_text(json.dumps(key, indent=2))
    return out / "expert.html", out / "expert_key.json"


def _agrees(field: str, expert: str, tags: dict) -> bool:
    if field == "euro_ncap":
        return expert in tags["euro_ncap"] or (expert == "none" and not tags["euro_ncap"])
    return expert == tags[field]


def _pipe_value(field: str, expert: str, tags: dict) -> str:
    """The pipeline's single value for kappa: for Euro NCAP (a list) the expert's choice if listed, else the first."""
    if field != "euro_ncap":
        return tags[field]
    t = tags["euro_ncap"]
    return expert if expert in t else (t[0] if t else "none")


def score_expert(answer_csvs: list[Path], key_json: Path, min_agree: float = 0.7, min_kappa: float = 0.4) -> dict:
    """Per rater and field: agreement with the pipeline's tag (share, Wilson 95%), Cohen's kappa, top disagreements;
    a field counts as expert-supported if agreement >= min_agree and kappa >= min_kappa (set before scoring)."""
    key = {int(k): v for k, v in json.loads(Path(key_json).read_text()).items()}
    raters, answers = {}, {}
    for p in answer_csvs:
        rows = list(csv.DictReader(Path(p).open(encoding="utf-8-sig")))
        name = next((r.get("reviewer") for r in rows if r.get("reviewer")), Path(p).stem)
        ans = {int(r["item"]): r for r in rows if r.get("item", "").strip().isdigit() and int(r["item"]) in key}
        answers[name] = ans
        out = {"answered": sum(bool(a.get("hazard")) for a in ans.values()), "fields": {}}
        hz = [a["hazard"] for a in ans.values() if a.get("hazard")]
        p_, lo, hi = wilson(sum(h == "yes" for h in hz), len(hz))
        out["hazard_visible"] = {"k": sum(h == "yes" for h in hz), "n": len(hz), "share": p_, "ci95": [lo, hi]}
        for f in FIELDS:
            pairs = [(a[f], key[i]) for i, a in ans.items() if a.get(f) and a[f] != "cant_tell"]
            k = sum(_agrees(f, e, t) for e, t in pairs)
            share, lo, hi = wilson(k, len(pairs))
            kap = cohen_kappa([e for e, _ in pairs], [_pipe_value(f, e, t) for e, t in pairs]) if pairs else float("nan")
            dis = Counter((_pipe_value(f, e, t), e) for e, t in pairs if not _agrees(f, e, t))
            out["fields"][f] = {"n": len(pairs), "agree": k, "share": share, "ci95": [lo, hi], "kappa": kap,
                                "supported": bool(pairs) and share >= min_agree and kap >= min_kappa,
                                "top_disagreements": [{"pipeline": a, "expert": b, "n": m}
                                                      for (a, b), m in dis.most_common(5)]}
        raters[name] = out
    agreement = {}
    names = list(answers)
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            a, b = answers[names[x]], answers[names[y]]
            ks = {}
            for f in FIELDS:
                both = [i for i in a if i in b and a[i].get(f) and b[i].get(f)]
                ks[f] = cohen_kappa([a[i][f] for i in both], [b[i][f] for i in both])
            agreement[f"{names[x]} vs {names[y]}"] = ks
    return {"items": len(key), "rule": {"min_agree": min_agree, "min_kappa": min_kappa}, "raters": raters,
            "agreement": agreement}


def review_pack(run: Path, out_zip: Path | None = None) -> Path:
    """Zip the blind review page and its clips for a second reviewer. The answer key is never included."""
    page, clips = run / "review.html", run / "review_clips"
    if not page.exists() or not clips.is_dir():
        raise FileNotFoundError(f"{page} / {clips} not found: build the review with `review-sheet` first")
    out_zip = out_zip or run / "review_pack.zip"
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(page, "review/review.html")
        for c in sorted(clips.glob("*.mp4")):
            z.write(c, f"review/review_clips/{c.name}")
        z.writestr("review/HOW_TO_REVIEW.txt", HOW_TO)
    names = zipfile.ZipFile(out_zip).namelist()
    assert not any("key" in n for n in names), "answer key must not be packed"
    return out_zip


HOW_TO = """Blind dashcam review - instructions for the second reviewer

1. Unzip this folder anywhere and open review/review.html in Chrome, Edge or Firefox (no internet needed).
2. Type your name at the top.
3. For every item, watch the short clip (S = slow motion, R = replay) and choose what happens to the camera car:
   1 close call / collision, 2 hard braking with no conflict, 3 normal driving, 4 can't tell.
   Optionally tick what made the scene look risky.
4. Judge only what you see. Do not discuss the clips with the first reviewer until you have both exported.
5. Press Export CSV at the end and send back the file review_answers_<your name>.csv.

Your answers are saved in the browser as you go, so you can close it and continue later.
"""


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>SOTIF Tag Check</title>
<style>
:root{--bg:#f7f7f5;--fg:#1d1d1b;--muted:#6b6b66;--card:#fff;--line:#ddd;--acc:#2f5bd3}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ececea;--muted:#9d9d97;--card:#21211f;--line:#3a3a37;--acc:#7ea0ff}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif}
main{max-width:1100px;margin:0 auto;padding:16px}
header{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:10px}
h1{font-size:18px;margin:0 auto 0 0} .muted{color:var(--muted)} .hint{color:var(--muted);font-size:13px;margin:2px 0 4px}
button,input[type=text],select{font:inherit;padding:6px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg)}
select{width:100%} button{cursor:pointer} button.primary{background:var(--acc);color:#fff;border-color:var(--acc)} button.on{outline:2px solid var(--acc)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
video{display:block;width:100%;max-width:min(100%,calc(55vh*16/9));margin:0 auto;border-radius:6px;background:#000}
.ctl{display:flex;gap:8px;justify-content:center;flex-wrap:wrap;margin:8px 0}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:12px 20px;margin-top:6px}
@media (max-width:700px){.cols{grid-template-columns:1fr}}
label{display:block;padding:2px 0;cursor:pointer}
textarea{width:100%;box-sizing:border-box;font:inherit;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:6px}
.bar{height:6px;background:var(--line);border-radius:3px;margin:8px 0}.bar i{display:block;height:100%;background:var(--acc);border-radius:3px}
</style></head><body><main>
<header><h1>SOTIF tag check</h1><input type="text" id="who" placeholder="Your name" size="12">
<span class="muted" id="prog"></span>
<button onclick="go(-1)">&larr; Prev</button><button onclick="go(1)">Next &rarr;</button>
<button class="primary" onclick="exportCsv()">Export CSV</button></header>
<p class="muted">Each clip is an event an automatic miner found in dashcam footage; the moment of interest is near the
middle. Tag what you see, using the fixed lists (choose "can't tell" when the video does not show it). Answers are kept
in this browser; press <b>Export CSV</b> when done.</p>
<div class="bar"><i id="pbar"></i></div>
<div class="card"><video id="vid" muted playsinline loop autoplay></video>
<div class="ctl"><button onclick="rate(0.25)" id="r0.25">0.25&times;</button><button onclick="rate(0.5)" id="r0.5">0.5&times;</button>
<button onclick="rate(1)" id="r1">1&times;</button><button onclick="replay()">Replay</button></div>
<div class="cols"><div><b>Is a hazardous event visible?</b><div id="hazard"></div></div><div id="fields1"></div>
<div id="fields2"></div><div><b>Note</b><textarea id="note" rows="3" placeholder="Optional"></textarea></div></div></div>
</main><script>
const ITEMS=__ITEMS__, VOCAB=__VOCAB__, HINTS=__HINTS__, HAZARD=__HAZARD__, KEY="sotif-tag-check-"+__TAG__;
const FIELDS=["triggering_condition","kinematic_hazard","euro_ncap","actor"];
const TITLE={triggering_condition:"Triggering condition",kinematic_hazard:"Kinematic hazard",euro_ncap:"Euro NCAP 2026 scenario",actor:"Primary road user"};
let ans={}, who=""; try{ans=JSON.parse(localStorage.getItem(KEY)||"{}");who=localStorage.getItem(KEY+"-who")||""}catch(e){}
let i=0, speed=1; const vid=document.getElementById("vid"), whoEl=document.getElementById("who"); whoEl.value=who;
whoEl.oninput=()=>{who=whoEl.value;try{localStorage.setItem(KEY+"-who",who)}catch(e){}};
function save(){try{localStorage.setItem(KEY,JSON.stringify(ans))}catch(e){}}
function cur(){return ITEMS[i]} function a(){return ans[cur().item]||(ans[cur().item]={hazard:"",note:""})}
function rate(r){speed=r;vid.playbackRate=r;document.querySelectorAll(".ctl button[id]").forEach(b=>b.classList.toggle("on",b.id==="r"+r))}
function replay(){vid.currentTime=0;vid.play()}
function sel(f){const r=a(), opts=["",...VOCAB[f],"cant_tell"];
 return `<b>${TITLE[f]}</b><div class="hint">${HINTS[f]}</div><select data-f="${f}">`+
  opts.map(o=>`<option value="${o}" ${r[f]===o?"selected":""}>${o?o.replace(/_/g," "):"\\u2014 choose \\u2014"}</option>`).join("")+`</select>`}
function render(){const r=a(); vid.src=cur().src; vid.onloadeddata=()=>{vid.playbackRate=speed}; vid.play().catch(()=>{});
 document.getElementById("hazard").innerHTML=HAZARD.map(([k,t])=>`<label><input type="radio" name="h" value="${k}" ${r.hazard===k?"checked":""}> ${t}</label>`).join("");
 document.getElementById("fields1").innerHTML=sel("triggering_condition")+"<div style='height:8px'></div>"+sel("kinematic_hazard");
 document.getElementById("fields2").innerHTML=sel("euro_ncap")+"<div style='height:8px'></div>"+sel("actor");
 document.getElementById("note").value=r.note||"";
 document.querySelectorAll('#hazard input').forEach(e=>e.onchange=()=>{a().hazard=e.value;save();progress()});
 document.querySelectorAll('select[data-f]').forEach(e=>e.onchange=()=>{a()[e.dataset.f]=e.value;save();progress()});
 progress()}
function complete(x){const r=ans[x.item];return r&&r.hazard&&FIELDS.every(f=>r[f])}
function progress(){const done=ITEMS.filter(complete).length;
 document.getElementById("prog").textContent=`Item ${i+1} / ${ITEMS.length} \\u00b7 ${done} complete`;
 document.getElementById("pbar").style.width=(100*done/ITEMS.length)+"%"}
function go(d){i=Math.min(ITEMS.length-1,Math.max(0,i+d));render()}
document.getElementById("note").oninput=e=>{a().note=e.target.value;save()};
document.addEventListener("keydown",e=>{if(["TEXTAREA","INPUT","SELECT"].includes(e.target.tagName))return;
 if(e.key==="ArrowRight")go(1);else if(e.key==="ArrowLeft")go(-1);
 else if(e.key===" "){e.preventDefault();vid.paused?vid.play():vid.pause()}
 else if(e.key==="s"||e.key==="S")rate(speed===1?0.25:1); else if(e.key==="r"||e.key==="R")replay()});
function exportCsv(){const rows=[["item","hazard",...FIELDS,"note","reviewer"]];
 ITEMS.forEach(x=>{const r=ans[x.item]||{};rows.push([x.item,r.hazard||"",...FIELDS.map(f=>r[f]||""),r.note||"",who])});
 const csv=rows.map(r=>r.map(v=>'"'+String(v).replace(/"/g,'""')+'"').join(",")).join("\\n");
 const b=new Blob([csv],{type:"text/csv"}),u=URL.createObjectURL(b),l=document.createElement("a");
 l.href=u;l.download="expert_answers"+(who?"_"+who.replace(/\\W+/g,"_"):"")+".csv";l.click();URL.revokeObjectURL(u)}
rate(1); render();
</script></body></html>"""
