"""Collect every number the paper cites from the pipeline outputs. Usage: collect_numbers.py RUN_ROOT OUT.json"""
import json, re, sys
from pathlib import Path
import nbformat, numpy as np, pandas as pd
ROOT = Path(sys.argv[1]); sys.path.insert(0, str(ROOT / "analysis_code")); sys.path.insert(0, str(Path(__file__).parent)); 
from lib.ai_lexicon import compile_grouped_ai_regex
from compare_runs import metrics, logit_or, GOVERNANCE
A = ROOT / "outputs/analysis"; M = metrics(ROOT); N = {k: str(v) if not isinstance(v, (int, np.integer)) else f"{v:,}" for k, v in M.items()}
rx, nm = compile_grouped_ai_regex(); NAMED = {"named_decoder_only", "named_encoder_decoder", "named_image_generator"}; U = {"general_ai", "generative_ai"}
w = pd.read_parquet(ROOT / "outputs/macro/works_metadata_filtered.parquet"); w = w[w.publication_year == 2026]
H = [{nm[m.lastgroup] for m in rx.finditer(t)} if isinstance(t, str) else set() for t in w.abstract]
a = sum(bool(h & U) and not h & NAMED for h in H); b = sum(bool(h & NAMED) for h in H)
N.update(x_only=str(a), x_model=str(b), x_ratio=f"{a / b:.1f}")
t = pd.read_parquet(ROOT / "outputs/macro/term_counts_by_year.parquet").set_index("publication_year")
for g in ("general_ai", "generative_ai", "llm", "named_decoder_only"):
    for y in range(2018, 2027): N[f"x_{g}_{y}"] = f"{t.loc[y, 'hits_' + g] / t.loc[y, 'n_works'] * 1000:.0f}"
c = pd.read_csv(A / "06c_collocations.csv")
for r in c[c.collocate.isin(GOVERNANCE)].itertuples():
    k = "umb" if r.node.startswith("AI") else "llm" if r.node.startswith("LLM") else "named"
    N[f"g_{k}_{r.collocate}"] = str(r.f_joint); N[f"mi_{k}_{r.collocate}"] = f"{r.mi:.2f}"
    N[f"mineg_{k}"] = str(int(N.get(f"mineg_{k}", 0)) + (r.mi < 0)); N[f"gn_{k}"] = str(int(N.get(f"gn_{k}", 0)) + 1)
for cell in nbformat.read(ROOT / "analysis_code/06c_collocations.ipynb", 4).cells:
    for o in cell.get("outputs", []):
        s = o.get("text", "")
        if "content tokens" in s:
            N["x_tokens"] = f"{int(re.search(r'content tokens: (\d+)', s)[1]):,}"
            N["x_nodes_umb"] = f"{int(re.search(r'AI \(umbrella\)\s+(\d+)', s)[1]):,}"; N["x_nodes_named"] = f"{int(re.search(r'named system\s+(\d+)', s)[1]):,}"
def orr(d, y, x, extra=" + year_c"):
    o, lo, hi, p = logit_or(d, f"{y} ~ {x}{extra}", x, "work_id"); return dict(o=f"{o:.2f}", ci=f"[{lo:.2f}, {hi:.2f}]", p=p)
p = pd.read_parquet(A / "04e_polarity_per_mention.parquet"); p["neg"] = p.negated.astype(int); p["year_c"] = p.publication_year - 2024
q = p[p.verb_class.isin(["cognitive_mental", "instrumental_tool"])].copy(); q["cog"] = (q.verb_class == "cognitive_mental").astype(int); N["x_cog"] = orr(q, "neg", "cog")
m = pd.read_parquet(A / "06b_mentions_by_group.parquet"); u = m[m.cluster == "abstraction"].copy(); u["c"] = u.is_classifier.astype(int); N["x_clf"] = orr(u, "c", "year_c", "")
wp = pd.read_parquet(A / "06e_work_profiles.parquet"); p["vc"] = p.work_id.map(wp.set_index("work_id").venue_class)
r = p.groupby("vc").neg.mean() * 100
for k, v in (("j", "journal article"), ("c", "conference"), ("p", "preprint / repository")): N[f"x_neg_{k}"] = f"{r[v]:.1f}"
N["x_topvenue"] = wp.venue.value_counts().index[0]
json.dump(N, open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
