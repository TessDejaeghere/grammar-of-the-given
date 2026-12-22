"""Compute the CLIN paper's data/result numbers for a pipeline run and compare two runs.

    python compare_runs.py                         # September (repo) vs outputs_2026-12
    python compare_runs.py --a ROOT_A --b ROOT_B --out FILE.md

Each root must hold outputs/ (and analysis_code/ for executed-notebook text).
Numbers are recomputed from the output tables; where a paper number came from an
ad-hoc calculation, the definition used here is stated next to it and was checked
against the September values.
"""
from __future__ import annotations

import argparse
import json
import regex as re
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME / "analysis_code"))
from lib.ai_lexicon import AI_GROUPS  # noqa: E402

GOVERNANCE = ["ethical", "responsible", "ethic", "ethics", "explainable", "trustworthy",
              "disclosure", "accountability", "accountable", "transparency", "fairness"]


def logit_or(df, formula, term, groups):
    r = smf.logit(formula, data=df).fit(disp=False, cov_type="cluster",
                                        cov_kwds={"groups": df[groups]})
    ci = r.conf_int().loc[term]
    return float(np.exp(r.params[term])), float(np.exp(ci[0])), float(np.exp(ci[1])), float(r.pvalues[term])


def fmt_or(t):
    o, lo, hi, p = t
    return f"{o:.2f} [{lo:.2f}, {hi:.2f}], p={p:.3g}"


def metrics(root: Path) -> dict:
    O = root / "outputs"
    A = O / "analysis"
    M: dict[str, object] = {}

    # ---------------------------------------------------------------- data
    wm = pd.read_parquet(O / "macro" / "works_metadata_filtered.parquet")
    M["Data: filtered abstracts (n)"] = len(wm)
    for y in range(2022, 2027):
        M[f"Data: abstracts {y}"] = int((wm.publication_year == y).sum())
    M["Data: latest publication_date"] = str(wm.publication_date.max())
    conc = wm["concepts"].dropna().str.split("|").explode().str.strip()
    conc = conc[conc != ""].value_counts()
    M["Data: top concepts"] = "; ".join(f"{k} {v:,}" for k, v in conc.head(3).items())
    M["Data: top types"] = "; ".join(f"{k} {v:,}" for k, v in wm.type.value_counts().head(3).items())
    M["Data: top first-author countries"] = "; ".join(
        f"{k} {v:,}" for k, v in wm.first_country.value_counts().head(3).items())

    idx = pd.read_parquet(O / "clean" / "index.parquet")
    ai_idx = idx[idx.in_ai_corpus]
    M["Full text: retrieved (post-2022 with text)"] = len(idx)
    M["Full text: pass cleaning"] = int(idx.kept.sum())
    M["Full text: AI corpus (n)"] = len(ai_idx)
    M["Full text: median tokens, AI corpus"] = int(ai_idx.n_tokens_approx.median())
    M["Full text: median tokens, all clean docs"] = int(idx[idx.kept].n_tokens_approx.median())
    for y, n in ai_idx.publication_year.value_counts().sort_index().items():
        M[f"Full text: AI corpus {int(y)}"] = int(n)

    # ---------------------------------------------------------------- de-specification
    tc = pd.read_parquet(O / "macro" / "term_counts_by_year.parquet").set_index("publication_year")
    r = tc["hits_general_ai"] / tc["n_works"] * 1000
    M["Despec: umbrella hits /1000 abstracts 2018"] = round(float(r.get(2018, np.nan)), 1)
    M["Despec: umbrella hits /1000 abstracts 2022"] = round(float(r.get(2022, np.nan)), 1)
    M["Despec: umbrella hits /1000 abstracts 2026"] = round(float(r.get(2026, np.nan)), 1)
    w = wm[wm.publication_year.between(2018, 2026)].dropna(subset=["abstract"]).copy()
    um = re.compile("|".join(AI_GROUPS["general_ai"] + AI_GROUPS["generative_ai"]), re.I)
    nm = re.compile("|".join(AI_GROUPS["named_decoder_only"] + AI_GROUPS["named_encoder_decoder"]
                             + AI_GROUPS["named_image_generator"]), re.I)
    w["u"] = w.abstract.map(lambda s: bool(um.search(s)))
    w["n"] = w.abstract.map(lambda s: bool(nm.search(s)))
    co = w[w.u].groupby("publication_year")["n"].agg(["mean", "size"])
    for y in (2023, 2026):
        if y in co.index:
            M[f"Despec: umbrella abstracts also naming a model, {y}"] = (
                f"{co.loc[y, 'mean']:.1%} (n={int(co.loc[y, 'size'])})")
    # Paper's 10.6 : 1 = abstracts with >=1 umbrella "AI" hit (general_ai) per abstract
    # naming a decoder-only model family (term_counts_by_year, 2026: 149 / 14).
    if 2026 in tc.index:
        g, d = tc.loc[2026, "n_general_ai"], tc.loc[2026, "n_named_decoder_only"]
        M["Despec: 2026 umbrella-AI : named-decoder abstracts"] = f"{g / max(d, 1):.1f} : 1 ({int(g)} vs {int(d)})"

    # ---------------------------------------------------------------- classifier slot
    mg = pd.read_parquet(A / "06b_mentions_by_group.parquet")
    umb = mg[mg.cluster == "abstraction"]; nam = mg[mg.cluster == "named"]
    M["Classifier: umbrella mentions (n)"] = len(umb)
    M["Classifier: named mentions (n)"] = len(nam)
    M["Classifier: umbrella in Classifier slot"] = f"{umb.is_classifier.mean():.1%}"
    M["Classifier: named in Classifier slot"] = f"{nam.is_classifier.mean():.1%}"
    M["Classifier: umbrella as active subject"] = f"{umb.is_active.mean():.1%}"
    gc = pd.read_csv(A / "06b_group_contrasts.csv")
    def csv_or(df, model, term):
        row = df[(df.model == model) & (df.term == term)].iloc[0]
        return f"{row.odds_ratio:.2f} [{row.ci_low:.2f}, {row.ci_high:.2f}], p={row.p:.3g}"
    M["Classifier: OR classifier ~ named (umbrella ref)"] = csv_or(gc, "classifier ~ named", "is_named")
    am = pd.read_csv(A / "06a_models.csv")
    M["Classifier: OR active, AI vs HUMAN"] = csv_or(am, "active ~ actor + year", "C(cat)[T.AI]")
    cl_y = umb.groupby("publication_year").is_classifier.mean()
    M["Classifier: umbrella Classifier share by year"] = " · ".join(
        f"{int(y)}: {v:.1%}" for y, v in cl_y.items())

    # ---------------------------------------------------------------- process types
    vc = pd.read_csv(A / "06b_verbclass_by_cluster.csv", index_col=0)
    diff = (vc.loc["abstraction"] - vc.loc["named"]).sort_values()
    M["Process types: umbrella minus named (pp)"] = " · ".join(
        f"{k} {v * 100:+.1f}" for k, v in diff.items())
    pol = pd.read_parquet(A / "04e_polarity_per_mention.parquet")
    neg_vc = pol.groupby("verb_class").negated.mean()
    for k in ("cognitive_mental", "instrumental_tool"):
        if k in neg_vc:
            M[f"Process types: negated share, {k}"] = f"{neg_vc[k]:.1%}"

    # ---------------------------------------------------------------- anthropomorphism
    an = pd.read_parquet(A / "06f_anthro_per_sentence.parquet")
    cats = ["Cognizer", "Products_of_cognition", "Emotion", "Communication", "Agent",
            "Human_role_analogy", "Names_and_pronouns", "Biological_metaphors"]
    M["Anthro: AI sentences (n)"] = len(an)
    M["Anthro: any anthropomorphizing predication"] = f"{an.any_category.mean():.1%}"
    for c in cats:
        M[f"Anthro: {c}"] = f"{an[c].mean():.2%} (n={int(an[c].sum())})"
    emo = Counter(an.loc[an.Emotion.astype(bool), "Emotion_cue"].astype(str).str.lower())
    M["Anthro: Emotion hits that are 'struggle'"] = f"{emo.get('struggle', 0)} of {int(an.Emotion.sum())}"
    M["Anthro: entrenched-term sentences"] = f"{an.entrenched_term.mean():.1%}"
    M["Anthro: entrenched OR predication"] = f"{(an.entrenched_term.astype(bool) | an.any_category.astype(bool)).mean():.1%}"
    cs = pd.read_csv(A / "06f_category_summary.csv", index_col=0)
    tot = cs.n_sentences.sum()
    M["Anthro: negated share of hits (weighted)"] = f"{(cs.negated_share * cs.n_sentences).sum() / tot:.1%}"
    M["Anthro: sentences per year"] = " · ".join(
        f"{int(y)}: {n:,}" for y, n in an.publication_year.value_counts().sort_index().items())

    # ---------------------------------------------------------------- collocations
    col = pd.read_csv(A / "06c_collocations.csv")
    M["Collocation: rows (node x collocate)"] = len(col)
    gov_umb = col[(col.node == "AI (umbrella)") & col.collocate.isin(GOVERNANCE)]
    gov_named = col[(col.node != "AI (umbrella)") & col.collocate.isin(GOVERNANCE)]
    M["Collocation: governance lexemes with umbrella"] = ", ".join(
        f"{r.collocate} {r.f_joint}" for r in gov_umb.itertuples()) or "none"
    M["Collocation: governance lexemes with named/LLM"] = ", ".join(
        f"{r.node}:{r.collocate}" for r in gov_named.itertuples()) or "none (0)"

    # ---------------------------------------------------------------- agent suppression
    nom = pd.read_parquet(A / "04d_nominalizations.parquet")
    M["Suppression: AI-action nominals without doer"] = f"{(~nom.agent_present.astype(bool)).mean():.1%} (n={len(nom):,})"
    pas = pd.read_parquet(A / "06d_passives.parquet")
    M["Suppression: passives without by-agent"] = f"{(~pas.agent_present.astype(bool)).mean():.1%} (n={len(pas):,})"
    # Discourse rank exactly as fig_agent_suppression.py (filtered named companies):
    src = (HOME / "analysis_code" / "fig_agent_suppression.py").read_text(encoding="utf-8")
    src = src.split("# Plot")[0].replace("ROOT = Path.cwd()", "ROOT = __root__")
    ns = {"__root__": root}
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src, "fig_agent_suppression.py", "exec"), ns)
    M["Suppression: agentless passives traced (n)"] = len(ns["ag"])
    M["Suppression: company same sentence"] = f"{ns['same_sent']:.1f}%"
    M["Suppression: company within ±3 sentences"] = f"{ns['window']:.1f}%"
    M["Suppression: company anywhere in work"] = f"{ns['same_work']:.1f}%"

    # ---------------------------------------------------------------- modality
    mod = pd.read_csv(A / "04b_modality_per_sentence.csv")[["work_id", "sent_id", "auto_label"]]
    m = mg[mg.cluster.isin(["abstraction", "named"])].merge(mod, on=["work_id", "sent_id"])
    m["is_bare"] = m.auto_label.eq("bare").astype(int)
    M["Modality: named mentions in bare clauses"] = f"{m[m.cluster == 'named'].is_bare.mean():.1%}"
    M["Modality: umbrella mentions in bare clauses"] = f"{m[m.cluster == 'abstraction'].is_bare.mean():.1%}"
    M["Modality: OR bare ~ named"] = csv_or(gc, "bare ~ named", "is_named")
    for cl, lab in (("named", "named"), ("abstraction", "umbrella")):
        sub = m[m.cluster == cl].copy()
        sub["is_classifier"] = sub.is_classifier.astype(int)
        M[f"Modality: OR bare ~ classifier, {lab} only"] = fmt_or(
            logit_or(sub, "is_bare ~ is_classifier + year_c", "is_classifier", "work_id"))
    by = m.groupby("publication_year").is_bare.mean()
    M["Modality: bare share by year"] = " · ".join(f"{int(y)}: {v:.1%}" for y, v in by.items())

    # ---------------------------------------------------------------- venues
    wp = pd.read_parquet(A / "06e_work_profiles.parquet")
    vcs = wp.venue_class.value_counts(normalize=True)
    M["Venue: preprint + conference share of AI corpus works"] = (
        f"{vcs.get('preprint / repository', 0) + vcs.get('conference', 0):.1%}")
    M["Venue: works by class"] = "; ".join(f"{k} {v}" for k, v in wp.venue_class.value_counts().items())
    em = pd.read_csv(A / "06e_models.csv")
    def em_or(model, term):
        row = em[(em.model == model) & (em.term == term)]
        if row.empty:
            return "n/a"
        row = row.iloc[0]
        return f"{row.odds_ratio:.2f} [{row.ci_low:.2f}, {row.ci_high:.2f}], p={row.p:.3g}"
    M["Venue: OR named, preprint vs journal"] = em_or("named ~ venue", "C(vc)[T.preprint / repository]")
    M["Venue: OR named, conference vs journal"] = em_or("named ~ venue", "C(vc)[T.conference]")
    M["Venue: OR active per year, pooled"] = csv_or(am, "AI: active ~ year", "year_c")
    M["Venue: OR active per year, venue held constant"] = em_or("active ~ venue", "year_c")
    comp = pd.crosstab(wp.publication_year, wp.venue_class, normalize="index")
    for c in ("book / chapter", "conference"):
        if c in comp:
            M[f"Venue: {c} share of works 2022 → 2026"] = (
                f"{comp[c].get(2022, np.nan):.0%} → {comp[c].get(2026, np.nan):.0%}")
    vmap = wp.set_index("work_id").venue_class
    VREF = "C(vc, Treatment('journal article'))"
    p2 = pol.copy(); p2["vc"] = p2.work_id.map(vmap); p2["year_c"] = p2.publication_year - 2024
    p2 = p2[p2.vc.isin(["journal article", "conference", "preprint / repository", "book / chapter"])]
    p2["neg"] = p2.negated.astype(int)
    rates = p2.groupby("vc").neg.mean()
    M["Venue: negated AI predications, journal vs conference"] = (
        f"{rates.get('journal article', np.nan):.1%} vs {rates.get('conference', np.nan):.1%}")
    M["Venue: OR negation, conference vs journal"] = fmt_or(
        logit_or(p2, f"neg ~ {VREF} + year_c", f"{VREF}[T.conference]", "work_id"))
    a2 = an.copy(); a2["vc"] = a2.work_id.map(vmap); a2["year_c"] = a2.publication_year - 2024
    a2 = a2[a2.vc.isin(["journal article", "conference", "preprint / repository", "book / chapter"])]
    for col_, lab in (("any_category", "anthropomorphizing predication"), ("entrenched_term", "entrenched term")):
        a2["y"] = a2[col_].astype(int)
        rt = a2.groupby("vc").y.mean()
        M[f"Venue: {lab}, journal / preprint / conference"] = (
            f"{rt.get('journal article', np.nan):.1%} / {rt.get('preprint / repository', np.nan):.1%} / "
            f"{rt.get('conference', np.nan):.1%}")
        for v in ("preprint / repository", "conference"):
            M[f"Venue: OR {lab}, {v.split(' ')[0]} vs journal"] = fmt_or(
                logit_or(a2, f"y ~ {VREF} + year_c", f"{VREF}[T.{v}]", "work_id"))
    return M


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, default=HOME, help="first run root (default: repo = September)")
    ap.add_argument("--b", type=Path, default=HOME / "outputs_2026-12")
    ap.add_argument("--labels", nargs=2, default=["September 2026", "December 2026"])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--figs-a", type=Path, default=HOME / "backup_2026-09-pull" / "outputs" / "paper" / "figures",
                    help="figures of run A (default: the pristine September copy)")
    ap.add_argument("--figs-out", type=Path, default=None,
                    help="write side-by-side PNGs of the 7 CLIN figures here")
    args = ap.parse_args()
    ma = metrics(args.a)
    mb = metrics(args.b) if (args.b / "outputs" / "analysis" / "06f_anthro_per_sentence.parquet").exists() else {}
    keys = list(dict.fromkeys(list(ma) + list(mb)))
    lines = [f"| Measure | {args.labels[0]} | {args.labels[1]} |", "|---|---|---|"]
    section = None
    for k in keys:
        sec, name = k.split(": ", 1)
        if sec != section:
            lines.append(f"| **{sec}** | | |")
            section = sec
        fa = ma.get(k, ""); fb = mb.get(k, "")
        f = lambda v: f"{v:,}" if isinstance(v, (int, np.integer)) else str(v)
        lines.append(f"| {name} | {f(fa)} | {f(fb)} |")
    table = "\n".join(lines)
    if args.out:
        args.out.write_text(table + "\n", encoding="utf-8")
    print(table)
    if args.figs_out:
        made = side_by_side(args.figs_a, args.b / "outputs" / "paper" / "figures", args.figs_out, args.labels)
        print("\nside-by-side figures:", *[str(m) for m in made], sep="\n  ")
    return 0




# ------------------------------------------------------------------ side-by-side figures
CLIN_FIGS = {  # CLIN paper name -> pipeline figure file
    "corpus_overview": "fig35_corpus_overview.png",
    "despecification": "fig02_ai_terms_per_1000.png",
    "grammatical_roles": "fig32_role_distribution_umbrella.png",
    "process_types": "fig16_verbclass_by_cluster.png",
    "collocations": "fig30_collocation_scatter.png",
    "anthropomorphism_categories": "fig37_anthro_categories_by_year.png",
    "agent_suppression": "fig36_agent_suppression.png",
}


def side_by_side(dir_a: Path, dir_b: Path, out_dir: Path, labels) -> list[Path]:
    from PIL import Image, ImageDraw, ImageFont
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("arial.ttf", 44)
    except OSError:
        font = ImageFont.load_default()
    made = []
    for name, fn in CLIN_FIGS.items():
        pa, pb = dir_a / fn, dir_b / fn
        if not (pa.exists() and pb.exists()):
            continue
        ia, ib = Image.open(pa).convert("RGB"), Image.open(pb).convert("RGB")
        h = max(ia.height, ib.height)
        head = 80
        canvas = Image.new("RGB", (ia.width + ib.width + 40, h + head), "white")
        canvas.paste(ia, (0, head)); canvas.paste(ib, (ia.width + 40, head))
        d = ImageDraw.Draw(canvas)
        d.text((20, 15), labels[0], fill="black", font=font)
        d.text((ia.width + 60, 15), labels[1], fill="black", font=font)
        d.line([(ia.width + 20, 0), (ia.width + 20, h + head)], fill="#999999", width=3)
        out = out_dir / f"{name}_sept_vs_dec.png"
        canvas.save(out)
        made.append(out)
    return made


if __name__ == "__main__":
    raise SystemExit(main())
