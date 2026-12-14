"""Automated measurement of the RAG subsystem. Updates the AUTO blocks of REPORT.md.

    python eval/run_eval.py                    # retrieval metrics, all iterations, dev + test (~2 min)
    python eval/run_eval.py --answers 3        # plus end-to-end answers: baseline vs final, 3 repeats (~30 min locally)
    python eval/run_eval.py --check            # only the current system (RETRIEVAL_MODE in .env), prints, changes nothing
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from metrics import REFUSAL, add_noise, bootstrap_ci, fact_accuracy, mean, paired_bootstrap, question_scores  # noqa: E402

from chessrag.config import get_settings  # noqa: E402
from chessrag.embeddings import EmbeddingClient  # noqa: E402
from chessrag.ingest import ingest  # noqa: E402
from chessrag.rag import build_pipeline  # noqa: E402
from chessrag.retrieval import RetrievalOptions as R  # noqa: E402
from chessrag.store import VectorStore  # noqa: E402

CONFIGS = {
    "0 baseline": R(),
    "1 + hybrid BM25": R(hybrid=True),
    "2 + notation lookup": R(hybrid=True, notation=True),
    "3a + follow-up, LLM rewrite": R(hybrid=True, notation=True, followup="llm"),
    "3b + follow-up, previous question": R(hybrid=True, notation=True, followup="previous"),
    "4 + reranker (final)": R.advanced(),
    "ablation: final without BM25": R(notation=True, followup="previous", rerank=True),
}
BASE, FINAL = "0 baseline", "4 + reranker (final)"
TYPES = ["direct", "paraphrase", "notation", "followup", "switch", "multi"]
KS = (1, 3, 5, 10)
NOISE_SEEDS = range(5)
RESULTS = ROOT / "eval" / "results"


def measure(pipeline, questions, noise_seed: int | None = None) -> list[dict]:
    rows = []
    for i, q in enumerate(questions):
        text = q["question"] if noise_seed is None else add_noise(q["question"], random.Random(noise_seed * 1000 + i))
        started = time.perf_counter()
        hits = pipeline.retrieve(text, q["history"], top_k=max(KS))
        elapsed = (time.perf_counter() - started) * 1000
        texts = [h.content for h in hits]
        scores = question_scores(q["evidence"], texts, KS)
        top5 = question_scores(q["evidence"], texts[:5])
        rows.append({"id": q["id"], "type": q["type"], "ms": elapsed, "docs": [h.doc_id for h in hits[:5]], **scores,
                     "mrr": top5["mrr"], "context_precision": top5["context_precision"]})
    return rows


def answers(pipeline, questions, repeats: int, label: str) -> list[dict]:
    rows = []
    for run in range(repeats):
        for n, q in enumerate(questions, 1):
            started = time.perf_counter()
            text = pipeline.answer(q["question"], q["history"]).answer
            row = {"run": run, "id": q["id"], "type": q["type"], "s": time.perf_counter() - started, "answer": text}
            if q["evidence"]:
                row["accuracy"] = fact_accuracy(q["facts"], text)
            else:
                row["refused"] = float(bool(REFUSAL.search(text)))
            rows.append(row)
            print(f"\r  answers, {label}: run {run + 1}/{repeats}, {n}/{len(questions)} ", end="", flush=True)
    print()
    return rows


def col(rows, key, kind=None):
    return [r[key] for r in rows if kind is None or r["type"] == kind]


def pct(x: float) -> str:
    return f"{100 * x:+.0f}%"


def table(head: list[str], rows: list[list]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in line) + " |" for line in lines)


def update_report(blocks: dict[str, str]) -> None:
    path = ROOT / "REPORT.md"
    text = path.read_text(encoding="utf-8")
    for name, body in blocks.items():
        pattern = re.compile(rf"(<!-- AUTO:{name} -->\n).*?(<!-- /AUTO:{name} -->)", re.S)
        if not pattern.search(text):
            raise SystemExit(f"REPORT.md has no AUTO:{name} block")
        text = pattern.sub(lambda m: m[1] + body + "\n" + m[2], text)
    path.write_text(text, encoding="utf-8")


def retrieval_blocks(res: dict) -> dict[str, str]:
    blocks = {}
    for split in ("dev", "test"):
        base = res[BASE][split]
        rows = []
        for name in CONFIGS:
            rs = res[name][split]
            low, high = bootstrap_ci(col(rs, "recall@5"))
            up = pct(mean(col(rs, "recall@5")) / mean(col(base, "recall@5")) - 1) if name != BASE else "—"
            rows.append([name, f"**{mean(col(rs, 'recall@5')):.3f}**", f"{low:.2f}–{high:.2f}", up, f"{mean(col(rs, 'mrr')):.3f}",
                         f"{mean(col(rs, 'context_precision')):.3f}", f"{statistics.median(col(rs, 'ms')):.0f}",
                         f"{sorted(col(rs, 'ms'))[int(0.95 * len(rs))]:.0f}"])
        blocks[f"iterations-{split}"] = table(["Configuration", "Evidence Recall@5", "95% CI", "vs baseline", "MRR@5",
                                               "Context precision", "p50, ms", "p95, ms"], rows)

    test = {name: res[name]["test"] for name in CONFIGS}
    blocks["types"] = table(["Configuration", *[f"{t} ({len(col(test[BASE], 'mrr', t))})" for t in TYPES]],
                            [[n, *[f"{mean(col(test[n], 'recall@5', t)):.2f}" for t in TYPES]] for n in CONFIGS])
    blocks["topk"] = table(["Evidence Recall@k (test)", *[f"k={k}" for k in KS]],
                           [[n, *[f"{mean(col(test[n], f'recall@{k}')):.3f}" for k in KS]] for n in (BASE, FINAL)])

    noise = []
    for name in (BASE, FINAL):
        vals = [mean(col(rs, "recall@5")) for rs in res[name]["noise"]]
        noise.append([name, f"{mean(col(test[name], 'recall@5')):.3f}", f"{mean(vals):.3f} ± {statistics.stdev(vals):.3f}",
                      f"{min(vals):.3f}–{max(vals):.3f}"])
    blocks["noise"] = table(["Configuration", "clean", f"noisy, mean ± std of {len(NOISE_SEEDS)} seeds", "range"], noise)

    rows = []
    for metric in ("recall@5", "mrr"):
        p = paired_bootstrap(col(test[BASE], metric), col(test[FINAL], metric))
        rows.append([metric, f"{mean(col(test[BASE], metric)):.3f}", f"{mean(col(test[FINAL], metric)):.3f}", f"**{pct(p['uplift'])}**",
                     f"{pct(p['uplift_ci'][0])} … {pct(p['uplift_ci'][1])}", "yes" if p["uplift_ci"][0] > 0.3 else "no"])
    blocks["significance"] = table(["Metric (test)", "Baseline", "Final", "Uplift", "95% CI of the uplift (paired bootstrap)",
                                    "whole CI above +30%?"], rows)

    # sensitivity to the question mix: which share of notation + follow-up questions keeps the uplift at 30%?
    hard = ("notation", "followup")

    def part(name, is_hard):
        return mean(r["recall@5"] for r in test[name] if (r["type"] in hard) == is_hard)

    eb, ef, hb, hf = part(BASE, False), part(FINAL, False), part(BASE, True), part(FINAL, True)
    rows = []
    for share in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        b, f = (1 - share) * eb + share * hb, (1 - share) * ef + share * hf
        rows.append([f"{share:.0%}", f"{b:.3f}", f"{f:.3f}", pct(f / b - 1)])
    blocks["mix"] = table(["Share of notation + follow-up questions", "Baseline", "Final", "Uplift"], rows)
    misses = [f"`{r['id']}`" for r in test[FINAL] if r["recall@5"] < 1]
    blocks["misses"] = f"Test questions the final system still misses, fully or partly: {', '.join(misses) or 'none'}."
    return blocks


def answer_block(data: dict) -> str:
    rows = []
    for name in (BASE, FINAL):
        rs = data[name]
        runs = sorted({r["run"] for r in rs})
        known = [r for r in rs if "accuracy" in r]
        unknown = [r for r in rs if "refused" in r]
        per_run = [mean(r["accuracy"] for r in known if r["run"] == n) for n in runs]
        spread = f" ± {statistics.stdev(per_run):.3f}" if len(runs) > 1 else ""
        rows.append([name, f"**{mean(per_run):.3f}**{spread}",
                     *[f"{mean(r['accuracy'] for r in known if r['type'] == t):.2f}" for t in TYPES],
                     f"{mean(r['refused'] for r in unknown):.2f}", f"{statistics.median(r['s'] for r in rs):.1f}"])
    ids = sorted({r["id"] for r in data[BASE] if "accuracy" in r})
    per_q = {n: [mean(r["accuracy"] for r in data[n] if r["id"] == i) for i in ids] for n in (BASE, FINAL)}
    p = paired_bootstrap(per_q[BASE], per_q[FINAL])
    return table(["Configuration", f"Answer accuracy ({len(runs)} run{'s' * (len(runs) > 1)})", *TYPES, "refusal rate (unanswerable)", "p50 answer, s"], rows) + \
        f"\n\nUplift **{pct(p['uplift'])}**, 95% CI {pct(p['uplift_ci'][0])} … {pct(p['uplift_ci'][1])} (paired bootstrap over questions)."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--answers", type=int, default=0, metavar="N", help="also generate answers, N repeats")
    parser.add_argument("--answers-only", action="store_true", help="with --answers: skip the retrieval measurements")
    parser.add_argument("--check", action="store_true", help="measure only the current system and print")
    args = parser.parse_args()

    questions = json.loads((ROOT / "eval/questions.json").read_text(encoding="utf-8"))
    splits = {s: [q for q in questions if q["split"] == s and q["evidence"]] for s in ("dev", "test")}
    settings = get_settings()
    store = VectorStore(settings.database_url, settings.embedding_dim)
    store.init_schema()
    ingest(store, EmbeddingClient(settings), log=lambda _: None)  # the index always matches data/ before a measurement

    if args.check:
        pipeline = build_pipeline(settings)
        pipeline.retrieve("warm-up")
        rows = measure(pipeline, splits["test"])
        print(f"Current system: {settings.retrieval}")
        for key in ("recall@1", "recall@3", "recall@5", "mrr", "context_precision"):
            print(f"  {key:18} {mean(col(rows, key)):.3f}")
        for t in TYPES:
            print(f"  recall@5 {t:12} {mean(col(rows, 'recall@5', t)):.2f}  (n={len(col(rows, 'mrr', t))})")
        return

    RESULTS.mkdir(exist_ok=True)
    if not args.answers_only:
        res = {}
        for name, options in CONFIGS.items():
            pipeline = build_pipeline(settings, options)
            pipeline.retrieve("warm-up", [{"role": "user", "content": "warm-up"}])
            res[name] = {split: measure(pipeline, qs) for split, qs in splits.items()}
            if name in (BASE, FINAL):
                res[name]["noise"] = [measure(pipeline, splits["test"], seed) for seed in NOISE_SEEDS]
            print(f"{name:36} test recall@5 = {mean(col(res[name]['test'], 'recall@5')):.3f}", flush=True)

        env = (f"Last automated run: {datetime.now():%Y-%m-%d %H:%M} · {platform.system()} {platform.machine()} · embeddings "
               f"`{settings.embedding_model}` ({settings.embedding_dim} d) · LLM `{settings.chat_model}` · index {store.stats()['chunks']} "
               f"chunks · {len(splits['dev'])} dev / {len(splits['test'])} test answerable questions")
        (RESULTS / "retrieval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        update_report({"env": env, **retrieval_blocks(res)})

    if args.answers:
        qs = [q for q in questions if q["split"] == "test"]
        data = {name: answers(build_pipeline(settings, CONFIGS[name]), qs, args.answers, name) for name in (BASE, FINAL)}
        (RESULTS / "answers.json").write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        update_report({"answers": answer_block(data)})
    print("REPORT.md updated")


if __name__ == "__main__":
    main()
