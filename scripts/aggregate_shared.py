"""Summarise the shared-metric evaluations (scripts/shared_evals.py) and Adi's synthetic benchmark runs.

    python scripts/aggregate_shared.py --runs /oscar/scratch/exu51/krs-runs/w2 /oscar/scratch/exu51/krs-runs/w3 \
        --synthetic /oscar/scratch/exu51/krs-runs/synthetic --out results/shared

Reads <parent>/<run>/shared.json (one level below each --runs directory) and
<synthetic>/<preset>-s<seed>/metrics.csv, writes <out>/summary.md and <out>/synthetic.md plus the raw
tables as CSV. Missing sections print as "–" so partial results still aggregate.
"""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

DASH = "–"


def fmt(v, nd=2, sign=False):
    if v is None or v == "" or (isinstance(v, float) and v != v):
        return DASH
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def get(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d or d[k] is None:
            return default
        d = d[k]
    return d


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def run_label(res):
    return Path(res["run"]).name


# ----------------------------------------------------------------------------- shared.json


def table_section(results, sname, title):
    rows = []
    for r in results:
        t = get(r, "table", sname)
        if not t:
            continue
        cells = [run_label(r)]
        for md in ("on", "off", "shuffled"):
            m = t.get(md)
            cells += [fmt(get(m, "bits_per_token")), fmt(get(m, "first_token_acc"), 3), fmt(get(m, "first_token_refuse"), 3)]
        cells += [fmt(get(t.get(md), "em"), 3) for md in ("on", "off", "shuffled")]
        cells += [fmt(get(t.get(md), "refusal_rate"), 3) for md in ("on", "off", "shuffled")]
        rows.append(cells)
    if not rows:
        return ""
    header = ["run", "on bits/tok", "on acc1", "on refuse1", "off bits/tok", "off acc1", "off refuse1", "shuf bits/tok", "shuf acc1", "shuf refuse1",
              "EM on", "EM off", "EM shuf", "refusal on", "refusal off", "refusal shuf"]
    return f"### {title}\n\n" + md_table(header, rows) + "\n"


def leak_section(results):
    rows = []
    for r in results:
        lk = r.get("leak") or {}
        if not lk:
            continue
        cells = [run_label(r)]
        for src in ("tqa", "nq"):
            l = lk.get(src)
            cells += [fmt(get(l, "bits_per_token_masked"), 2, True), fmt(get(l, "bits_per_token"), 2, True), fmt(get(l, "nats_per_answer_masked"), 2, True),
                      fmt(get(l, "nats_per_answer"), 2, True), fmt(get(l, "first_token_acc_gap"), 3, True)]
        rows.append(cells)
    if not rows:
        return ""
    header = ["run", "TQA bits/tok masked", "TQA bits/tok raw", "TQA nats/ans masked", "TQA nats/ans raw", "TQA acc1 gap",
              "NQ bits/tok masked", "NQ bits/tok raw", "NQ nats/ans masked", "NQ nats/ans raw", "NQ acc1 gap"]
    return "### Leak, memory off: never-seen minus trained (positive = trained facts are easier for the base)\n\n" + md_table(header, rows) + "\n"


def lens_section(results):
    rows = []
    for r in results:
        lens = r.get("lens")
        if not lens:
            continue
        tr, orc = lens["tqa_trained_off"]["rows"], lens["tqa_oracle_off"]["rows"]
        on = lens["tqa_trained_on"]["rows"]
        rows.append([run_label(r), " ".join(f"{a['p_gold']:.2f}" for a in tr), " ".join(f"{a['p_gold']:.2f}" for a in orc),
                     " ".join(f"{a['p_gold']:.2f}" for a in on), f"{tr[-1]['top1']:.2f} / {orc[-1]['top1']:.2f} / {on[-1]['top1']:.2f}"])
    if not rows:
        return ""
    header = ["run", "p(gold) by layer, trained, off", "p(gold) by layer, never-seen, off", "p(gold) by layer, trained, on", "final top-1 trained off / never-seen off / trained on"]
    return ("### Logit lens: probability of the gold first answer token read from each block's residual (last entry = model output)\n\n"
            + md_table(header, rows) + "\n")


def relearn_section(results):
    rows = []
    for r in results:
        rl = r.get("relearn")
        if not rl:
            continue
        for lr, d in rl["lr"].items():
            c = d["curve"]
            rows.append([run_label(r), lr, " / ".join(f"{p['gap_first_token_acc']:+.2f}" for p in c), " / ".join(f"{p['gap_bits_per_token']:+.2f}" for p in c),
                         " / ".join(f"{p['target']['first_token_acc']:.2f}" for p in c), " / ".join(f"{p['control']['first_token_acc']:.2f}" for p in c),
                         f"{c[0]['target']['em']:.2f}→{c[-1]['target']['em']:.2f}", f"{c[0]['control']['em']:.2f}→{c[-1]['control']['em']:.2f}", fmt(d["gap_em_final"], 2, True)])
    if not rows:
        return ""
    steps = results[0].get("relearn", {}).get("steps_at") if results else None
    header = ["run", "lr", f"gap acc1 @ {steps}", f"gap bits/tok @ {steps}", "trained acc1", "never-seen acc1", "trained EM 0→end", "never-seen EM 0→end", "EM gap end"]
    return ("### Relearning, Louis's protocol: memory off and frozen, fine-tune on trained + never-seen facts together; gap = trained minus never-seen\n\n"
            + md_table(header, rows) + "\n")


def edit_section(results):
    rows = []
    for r in results:
        for key in sorted(k for k in r if k == "edit" or k.startswith("edit@")):
            e = r.get(key)
            if not e:
                continue
            b, n, c = e["before"], e["new"], e["changed"]
            label = "values only" if e.get("params") == "values" else "all memory params"
            rows.append([run_label(r), label, f"{e['steps']}@{e['lr']:g}", f"{b['new_on']['em']:.2f}→{n['new_on']['em']:.2f}", f"{b['new_on']['first_token_acc']:.2f}→{n['new_on']['first_token_acc']:.2f}",
                         fmt(n["new_off"]["refusal_rate"]), f"{b['retention_on']['em']:.2f}→{n['retention_on']['em']:.2f}", fmt(n.get("coqa_f1_on"), 3),
                         fmt(c["new_answer_on"]["em"]), fmt(c["old_answer_on"]["em"]), fmt(c["old_first_token_pick_on"]), f"{b['retention_on']['em']:.2f}→{c['retention_on']['em']:.2f}"])
    if not rows:
        return ""
    header = ["run", "trained", "steps@lr", "new facts EM on (before→after)", "new acc1 on", "new: refusal off", "retention EM", "CoQA F1 on", "changed: new EM", "changed: old EM", "changed: old first-token pick", "retention EM"]
    return ("### Memory-only learning: base frozen, only memory parameters train (new = never-seen facts; changed = trained facts with another answer)\n\n"
            + md_table(header, rows) + "\n")


def mi_section(mi_results):
    """Answer information by layer (scripts/mi_probe.py): InfoNCE bits, memory off, held-out trained minus never-seen."""
    if not mi_results:
        return ""
    rows_names = mi_results[0]["rows"]
    out = ["### Answer information by layer (contrastive critic, bits; the report's L8 measured post hoc)\n",
           f"Lower bound capped at {mi_results[0]['cap_bits']:.1f} bits. Each cell: held-out trained − never-seen with memory off (how much of the answer a critic "
           "trained on other facts can decode from the base's state); last two columns: the same at the final state with memory on, and never-seen with memory off.\n"]
    header = ["run"] + rows_names + ["final, memory on: held-out gap", "final, memory off: never-seen (abs)"]
    rows = []
    for r in mi_results:
        off = {d["row"]: d for d in r["modes"].get("off", [])}
        on = {d["row"]: d for d in r["modes"].get("on", [])}
        cells = [Path(r["run"]).name] + [fmt(off.get(n, {}).get("gap_bits"), 2, True) for n in rows_names]
        cells += [fmt(on.get("final", {}).get("gap_bits"), 2, True), fmt(off.get("final", {}).get("never_seen"), 2)]
        rows.append(cells)
    out.append(md_table(header, rows))
    out.append("Memory off, absolute bits on held-out trained facts by layer:\n")
    rows = [[Path(r["run"]).name] + [fmt({d["row"]: d for d in r["modes"].get("off", [])}.get(n, {}).get("heldout_trained"), 2) for n in rows_names] for r in mi_results]
    out.append(md_table(["run"] + rows_names, rows))
    return "\n".join(out) + "\n"


def shared_summary(results):
    out = ["# Shared metrics across runs\n", f"{len(results)} runs: " + ", ".join(run_label(r) for r in results) + "\n",
           "bits/tok = pooled answer NLL (incl. <eot>) in bits per token; acc1 = first answer token top-1; refuse1 = first token is a refusal start; "
           "EM / refusal = greedy generation. shuf = value tables shuffled (unrelated memories). Definitions: scripts/shared_evals.py, docs/consolidation.md.\n"]
    for sname, title in (("tqa_trained", "TriviaQA, trained facts"), ("tqa_oracle", "TriviaQA, never-seen (oracle split)"), ("tqa_unseen", "TriviaQA validation questions (never seen)"),
                         ("nq_trained", "NQ passages, trained (teacher-forced only)"), ("nq_oracle", "NQ passages, never-seen (teacher-forced only)"), ("coqa", "CoQA (reading comprehension)")):
        out.append(table_section(results, sname, title))
    out += [leak_section(results), lens_section(results), relearn_section(results), edit_section(results)]
    return "\n".join(x for x in out if x)


# ----------------------------------------------------------------------------- synthetic metrics.csv


def load_synthetic(root):
    """{preset: {model: {(stage, dataset, memory): [values over seeds]}}} for accuracy and refusal_rate."""
    acc, ref, seeds = defaultdict(lambda: defaultdict(lambda: defaultdict(list))), defaultdict(lambda: defaultdict(lambda: defaultdict(list))), defaultdict(set)
    for p in sorted(Path(root).glob("*-s*/metrics.csv")):
        preset, seed = p.parent.name.rsplit("-s", 1)
        seeds[preset].add(seed)
        with p.open() as f:
            for row in csv.DictReader(f):
                key = (row["stage"], row["dataset"], row["memory"] == "True")
                if row["accuracy"] not in ("", "None"):
                    acc[preset][row["model"]][key].append(float(row["accuracy"]))
                if row["refusal_rate"] not in ("", "None"):
                    ref[preset][row["model"]][key].append(float(row["refusal_rate"]))
    return acc, ref, seeds


def ms(vals, nd=2):
    if not vals:
        return DASH
    if len(vals) == 1:
        return f"{vals[0]:.{nd}f}"
    return f"{statistics.mean(vals):.{nd}f}±{statistics.pstdev(vals):.{nd}f}"


def synthetic_summary(root):
    acc, ref, seeds = load_synthetic(root)
    out = ["# Adi's synthetic benchmark on every architecture\n",
           "Facts = trained entity–relation questions (memory on unless noted), paraphrases = held-out templates of trained facts, reasoning = held-out arithmetic / comparison, "
           "unknown = never-trained associations. zero / shuffle = value tables zeroed / permuted. new = value-only training on new facts, changed = value-only training on edited facts "
           "(edit_test = new answer, old_edit_test = old answer). Mean±sd over seeds. Source: scripts/aggregate_shared.py --synthetic.\n"]
    for preset in sorted(acc):
        a, r = acc[preset], ref[preset]
        out.append(f"## preset `{preset}` (seeds {', '.join(sorted(seeds[preset]))})\n")
        header = ["model", "facts on", "paraphr. on", "facts off acc", "facts off refuse", "paraphr. off refuse", "unknown on refuse", "unknown on acc",
                  "reasoning on", "reasoning off", "zero: paraphr. acc", "shuffle: paraphr. acc", "shuffle: paraphr. refuse", "shuffle: reasoning",
                  "new facts: new_test on", "new facts: retention on", "changed: edit_test on", "changed: old_edit_test on", "changed: retention on"]
        rows = []
        for model in sorted(a):
            m, rr = a[model], r[model]
            rows.append([model, ms(m[("initial", "facts", True)]), ms(m[("initial", "paraphrases", True)]), ms(m[("initial", "facts", False)]), ms(rr[("initial", "facts", False)]),
                         ms(rr[("initial", "paraphrases", False)]), ms(rr[("initial", "unknown", True)]), ms(m[("initial", "unknown", True)]),
                         ms(m[("initial", "reasoning_test", True)]), ms(m[("initial", "reasoning_test", False)]), ms(m[("zero", "paraphrases", True)]),
                         ms(m[("shuffle", "paraphrases", True)]), ms(rr[("shuffle", "paraphrases", True)]), ms(m[("shuffle", "reasoning_test", True)]),
                         ms(m[("new_knowledge", "new_test", True)]), ms(m[("new_knowledge", "retention", True)]), ms(m[("changed_knowledge", "edit_test", True)]),
                         ms(m[("changed_knowledge", "old_edit_test", True)]), ms(m[("changed_knowledge", "retention", True)])])
        out.append(md_table(header, rows))
        # retrieval consistency (jaccard of read slots across paraphrases vs unrelated questions)
        rows = []
        for model in sorted(a):
            js, jd = [], []
            for d in sorted(Path(root).glob(f"{preset}-s*/{model}/retrieval.json")):
                try:
                    j = json.loads(d.read_text())
                except json.JSONDecodeError:
                    continue
                if j:
                    js.append(j["same_fact_jaccard"]); jd.append(j["different_fact_jaccard"])
            if js:
                rows.append([model, ms(js), ms(jd)])
        if rows:
            out.append("Retrieval consistency (Jaccard of the slots read at the answer position): same fact, other template vs unrelated question.\n\n"
                       + md_table(["model", "same fact", "different fact"], rows))
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", default=[], help="directories whose immediate children hold shared.json")
    p.add_argument("--shared_name", default="shared.json")
    p.add_argument("--extra", nargs="*", default=[], help="additional per-run json files whose `edit` section is shown too (e.g. shared_edit_values.json)")
    p.add_argument("--mi_name", default="mi.json", help="per-run output of scripts/mi_probe.py (appended to summary.md when present)")
    p.add_argument("--synthetic", default=None, help="root of the synthetic benchmark outputs")
    p.add_argument("--out", default="results/shared")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for d in args.runs:
        for f in sorted(Path(d).glob(f"*/{args.shared_name}")):
            try:
                r = json.loads(f.read_text())
            except json.JSONDecodeError as e:
                print(f"skip {f}: {e}")
                continue
            for name in args.extra:
                g = f.parent / name
                if g.exists():
                    try:
                        r[f"edit@{name}"] = json.loads(g.read_text()).get("edit")
                    except json.JSONDecodeError as e:
                        print(f"skip {g}: {e}")
            results.append(r)
    mi_results = []
    for d in args.runs:
        for f in sorted(Path(d).glob(f"*/{args.mi_name}")):
            try:
                mi_results.append(json.loads(f.read_text()))
            except json.JSONDecodeError as e:
                print(f"skip {f}: {e}")
    if results or mi_results:
        (out / "summary.md").write_text(shared_summary(results) + "\n" + mi_section(mi_results))
        with (out / "table.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["run", "set", "mode", "bits_per_token", "bits_per_token_masked", "nats_per_answer", "first_token_acc", "first_token_refuse", "em", "f1", "refusal_rate"])
            for r in results:
                for sname, t in (r.get("table") or {}).items():
                    for md, m in t.items():
                        if m:
                            w.writerow([run_label(r), sname, md] + [m.get(k) for k in ("bits_per_token", "bits_per_token_masked", "nats_per_answer", "first_token_acc", "first_token_refuse", "em", "f1", "refusal_rate")])
        print(f"wrote {out / 'summary.md'} ({len(results)} runs)")
    if args.synthetic and Path(args.synthetic).exists():
        (out / "synthetic.md").write_text(synthetic_summary(args.synthetic))
        print(f"wrote {out / 'synthetic.md'}")


if __name__ == "__main__":
    main()
