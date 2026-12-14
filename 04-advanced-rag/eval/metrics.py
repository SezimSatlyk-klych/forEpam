"""Retrieval and answer metrics. Pure functions, no I/O."""
from __future__ import annotations

import random
import re


def evidence_ranks(evidence: list[list[str]], texts: list[str]) -> list[int | None]:
    """For every required fact: 1-based rank of the first retrieved chunk that contains it, or None."""
    return [next((i for i, t in enumerate(texts, 1) if any(a in t for a in alts)), None) for alts in evidence]


def question_scores(evidence: list[list[str]], texts: list[str], ks=(1, 3, 5)) -> dict[str, float]:
    ranks = evidence_ranks(evidence, texts)
    scores = {f"recall@{k}": sum(r is not None and r <= k for r in ranks) / len(ranks) for k in ks}
    scores["mrr"] = sum(1 / r for r in ranks if r) / len(ranks)
    # share of the retrieved chunks that really carry a needed fact (signal vs noise in the prompt)
    useful = sum(any(a in t for alts in evidence for a in alts) for t in texts)
    scores["context_precision"] = useful / len(texts) if texts else 0.0
    return scores


def fact_accuracy(facts: list[str], answer: str) -> float:
    return sum(bool(re.search(f, answer, re.IGNORECASE)) for f in facts) / len(facts)


REFUSAL = re.compile(r"knowledge base (does not|doesn't) cover|not (covered|mentioned|found|provided|specified|included) in the "
                     r"(knowledge|context|provided|club)|(context|knowledge base) (does not|doesn't) (contain|mention|provide|include)", re.I)


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def bootstrap_ci(xs: list[float], n: int = 5000, seed: int = 0) -> tuple[float, float]:
    """95% CI of the mean over questions: how much the metric moves if other questions had been asked."""
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(xs, k=len(xs))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def paired_bootstrap(base: list[float], new: list[float], n: int = 5000, seed: int = 0) -> dict:
    """Paired comparison on the same questions: CI of the relative uplift and of the absolute difference."""
    rng = random.Random(seed)
    idx = range(len(base))
    diffs, rel = [], []
    for _ in range(n):
        s = rng.choices(idx, k=len(base))
        b, m = mean(base[i] for i in s), mean(new[i] for i in s)
        diffs.append(m - b)
        if b:
            rel.append(m / b - 1)
    diffs.sort()
    rel.sort()

    def ci(v):
        return v[int(0.025 * len(v))], v[int(0.975 * len(v))]

    return {"uplift": mean(new) / mean(base) - 1, "uplift_ci": ci(rel), "diff": mean(new) - mean(base), "diff_ci": ci(diffs)}


def add_noise(text: str, rng: random.Random) -> str:
    """Operational condition 'typed on a phone': lower case, no punctuation at the end, a typo in ~1 of 6 words.
    Chess notation (tokens with digits) is left intact: a typo there would change the question itself."""
    words = []
    for w in text.lower().rstrip("?.! ").split():
        if len(w) > 3 and w.isalpha() and rng.random() < 0.17:
            i = rng.randrange(len(w) - 1)
            w = rng.choice([w[:i] + w[i + 1:], w[:i] + w[i + 1] + w[i] + w[i + 2:]])  # drop or swap letters
        words.append(w)
    return " ".join(words)
