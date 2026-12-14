# Module 4 — Advanced RAG: kick-off and evaluation report

System under test: **ChessMentor**, the RAG chess coach from [Module 3](../03-rag/). This folder is a copy of that system plus the
evaluation environment and the improvements. The tables between `AUTO` comments are written by `eval/run_eval.py`.

<!-- AUTO:env -->
Last automated run: 2026-12-14 23:00 · Darwin arm64 · embeddings `nomic-embed-text` (768 d) · LLM `llama3.2` · index 77 chunks · 39 dev / 72 test answerable questions
<!-- /AUTO:env -->

## 1. Result in short

| | Baseline (Module 3) | Final | Change |
| --- | --- | --- | --- |
| **Evidence Recall@5** (primary, held-out test questions) | 0.632 | 0.965 | **+53%** |
| **Answer accuracy** (end-to-end control, §7) | 0.583 | 0.861 | +48% |
| Normal fluctuation of Evidence Recall@5 (rephrasing noise, 5 seeds) | ± 0.020 | ± 0.023 | |

In the baseline every third question reached the LLM **without the fact needed to answer it**. The losses were concentrated in two
places: chess notation (ECO codes, move orders) and follow-up questions. Four iterations fixed them. The final
answers improved too (§7).

## 2. Kick-off: which metrics matter here

**Who uses it.** Students and coaches of a chess club. They ask about openings, endgames and the club's own rules.
**What is valuable for them.** A correct answer that follows *this club's* documents. A wrong move order or an invented club rule is
worse than no answer, because a student will play it.

| Metric | What it tells | Value for this system | Decision |
| --- | --- | --- | --- |
| **Evidence Recall@5** | share of needed facts that are present in the 5 chunks given to the LLM | Very high. If the fact is not in the prompt, the LLM can only refuse or invent | **primary target** |
| **Answer accuracy** | share of needed facts present in the generated answer | Very high, this is what the user sees. But it mixes retrieval and LLM quality, is noisy and slow | **end-to-end control** |
| MRR@5 | how high the needed chunk is | Medium: shows ranking quality, and the first source is the one users open | secondary |
| Context precision | share of the 5 chunks that carry a needed fact | Medium: noise distracts small LLMs. The maximum here is about 0.2, since most questions need one chunk of five | watch |
| Retrieval latency p50 / p95 | delay added before the first token | Medium: an answer takes seconds anyway, so a delay below 1 s is acceptable | constraint: p95 < 1 s |
| Refusal rate on unanswerable questions | honesty when the KB has no answer | High, but depends mostly on the prompt and the LLM | watch, must not collapse |
| Throughput, cost per question | scaling | Low: one club, dozens of users | not measured |

**Why Evidence Recall and not document recall.** A document can be found while the wrong one of its chunks is returned. So every
question is labelled with short verbatim strings from the knowledge base ("evidence"), and a chunk counts only if it contains one.
For a question that needs two facts, each fact is worth half.

## 3. Evaluation set and environment

`eval/questions.json` (source: `eval/build_dataset.py`) has 123 questions, written and frozen **before the first measurement**.

| Type | Count | Example | Why it is here |
| --- | --- | --- | --- |
| direct | 20 | "How do I win the Lucena position?" | the easy case |
| paraphrase | 30 | "Where can I put my horse so that no pawn can ever kick it away?" | beginners do not know the terms |
| notation | 24 | "My game on Lichess was labelled C42. Which beginner mistake should I avoid?" | Lichess and chess.com label games like this |
| follow-up | 23 | *(after the Dutch Defence)* "Does it have any drawbacks?" | the UI is a chat |
| topic switch | 4 | a new topic in the middle of a chat | guards against over-using the history |
| multi | 10 | "Compare the Lucena and Philidor positions" | needs two facts |
| unanswerable | 12 | "How much does membership cost?" | honesty check, not part of recall |

- **Split:** every third question of each type is *dev* (39 answerable), the rest is *test* (72 answerable). Design decisions were made on
  dev only. The headline numbers are from test.
- **Operational conditions:** question type; top-k = 1, 3, 5, 10; clean and noisy typing (lower case, no punctuation, a typo in about
  one word of six, 5 random seeds); with and without chat history; latency.
- **Fluctuations:** (a) standard deviation over noise seeds, (b) bootstrap confidence intervals over questions, (c) a paired
  bootstrap of the uplift on the same questions.
- **Models:** fully local through Ollama, so anybody can repeat the run without a key: `nomic-embed-text` (768 d) and `llama3.2` (3B).
  Module 3 was designed for `text-embedding-3-small` and `gpt-4o` on DIAL; they were **not** measured here. The baseline
  uses the query and document prefixes `nomic-embed-text` expects, so it is not weakened artificially.

```bash
docker compose up -d && ollama pull nomic-embed-text && ollama pull llama3.2
cp .env.local-models .env
python eval/run_eval.py               # all iterations, updates this report (~5 min)
python eval/run_eval.py --answers 1   # plus end-to-end answers (~25 min; N = number of repeats)
python eval/run_eval.py --check       # only the current system; RETRIEVAL_MODE=baseline for the old one
```

## 4. Baseline and diagnosis

Baseline = Module 3 unchanged: embed the latest question, take the 5 nearest chunks. On dev:

| Type | Recall@5 | What goes wrong |
| --- | --- | --- |
| direct | 1.00 | nothing, there is nothing to improve here |
| multi | 0.88 | mostly fine |
| paraphrase | 0.70 | an everyday description lands near a similar but wrong topic |
| **notation** | **0.12** | for an embedding "C42" is a meaningless string, and "E97" is never written in the text: the document says "E60-E99" |
| **follow-up** | **0.12** | only the latest message is embedded, and "Does it have any drawbacks?" has no topic in it |

**Conclusion:** a better embedding model or other chunk sizes would not help first, because the query itself lacks the information or
carries it in a form that embeddings cannot read. This set the order of the work: lexical search → notation → chat history →
ranking.

## 5. Iterations

Each row adds one technique to the previous one. The code is in `chessrag/retrieval.py`, and each technique is a switch in `RetrievalOptions`.

**Dev (used for decisions)**

<!-- AUTO:iterations-dev -->
| Configuration | Evidence Recall@5 | 95% CI | vs baseline | MRR@5 | Context precision | p50, ms | p95, ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 baseline | **0.551** | 0.40–0.71 | — | 0.489 | 0.128 | 23 | 33 |
| 1 + hybrid BM25 | **0.744** | 0.59–0.87 | +35% | 0.574 | 0.169 | 25 | 41 |
| 2 + notation lookup | **0.795** | 0.67–0.92 | +44% | 0.674 | 0.185 | 23 | 31 |
| 3a + follow-up, LLM rewrite | **0.872** | 0.77–0.97 | +58% | 0.753 | 0.200 | 20 | 1090 |
| 3b + follow-up, previous question | **0.949** | 0.87–1.00 | +72% | 0.797 | 0.215 | 20 | 31 |
| 4 + reranker (final) | **0.974** | 0.92–1.00 | +77% | 0.891 | 0.221 | 647 | 857 |
| ablation: final without BM25 | **1.000** | 1.00–1.00 | +81% | 0.896 | 0.226 | 717 | 1040 |
<!-- /AUTO:iterations-dev -->

**Test (held out)**

<!-- AUTO:iterations-test -->
| Configuration | Evidence Recall@5 | 95% CI | vs baseline | MRR@5 | Context precision | p50, ms | p95, ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 baseline | **0.632** | 0.52–0.74 | — | 0.497 | 0.147 | 19 | 29 |
| 1 + hybrid BM25 | **0.688** | 0.58–0.79 | +9% | 0.548 | 0.158 | 23 | 41 |
| 2 + notation lookup | **0.757** | 0.65–0.85 | +20% | 0.654 | 0.172 | 24 | 34 |
| 3a + follow-up, LLM rewrite | **0.868** | 0.78–0.94 | +37% | 0.739 | 0.194 | 28 | 889 |
| 3b + follow-up, previous question | **0.882** | 0.81–0.95 | +40% | 0.762 | 0.197 | 26 | 36 |
| 4 + reranker (final) | **0.965** | 0.92–1.00 | +53% | 0.885 | 0.211 | 797 | 1104 |
| ablation: final without BM25 | **0.951** | 0.90–0.99 | +51% | 0.871 | 0.208 | 600 | 740 |
<!-- /AUTO:iterations-test -->

**Evidence Recall@5 by question type, test (number of questions in brackets)**

<!-- AUTO:types -->
| Configuration | direct (13) | paraphrase (20) | notation (16) | followup (15) | switch (2) | multi (6) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 baseline | 0.92 | 0.80 | 0.44 | 0.27 | 0.50 | 0.92 |
| 1 + hybrid BM25 | 0.92 | 0.75 | 0.69 | 0.33 | 0.50 | 0.92 |
| 2 + notation lookup | 0.92 | 0.75 | 1.00 | 0.33 | 0.50 | 0.92 |
| 3a + follow-up, LLM rewrite | 0.92 | 0.75 | 1.00 | 0.87 | 0.50 | 0.92 |
| 3b + follow-up, previous question | 0.92 | 0.75 | 1.00 | 0.93 | 0.50 | 0.92 |
| 4 + reranker (final) | 1.00 | 0.90 | 1.00 | 1.00 | 1.00 | 0.92 |
| ablation: final without BM25 | 1.00 | 0.90 | 1.00 | 0.93 | 1.00 | 0.92 |
<!-- /AUTO:types -->

### Iteration 1 — hybrid search (BM25 + vectors, reciprocal rank fusion)
*Hypothesis:* exact tokens (moves, names, codes) are what embeddings lose and keyword search keeps. The tokenizer strips move numbers, so
"3...Nxe4" matches "Nxe4".
*Result:* notation improved, but the total gain on test is only +9%, far below the +35% seen on dev and below the 30% goal. Paraphrases even lost a
little, because common words pull in wrong chunks.
*Why it is not enough:* BM25 finds "C42" only when it is an endpoint of the range "C42-C43". "E97" inside "E60-E99" has no matching token.

### Iteration 2 — chess notation lookup
*Hypothesis:* ECO codes and move orders are structured data, so they should be looked up, not searched by similarity. The documents already
have `eco` and `moves` annotations. A code is mapped to the narrowest range that contains it; a move order is mapped to the opening with the longest
matching line. Chunks of that document go first.
*Result:* notation questions on test reach 1.00. Follow-ups did not move, as expected.

### Iteration 3 — follow-up questions
Two variants were compared.
- **3a, LLM rewrite:** `llama3.2` turns the follow-up into a standalone question.
- **3b, previous question:** if the question points back ("it", "that", "And ...") or is very short, the previous user question is put in front of it.

*Result:* 3b was better on dev (0.95 against 0.90) and needs no LLM call. The small LLM often *answered or replaced* the question:
"What time is the Monday tactics session?" after a talk about the Lucena position became "What is the Lucena position?".
*Decision:* 3b. With a stronger LLM 3a may win, so the switch stays in the code. On test the two variants are close (0.868 and 0.882).

### Iteration 4 — cross-encoder reranking
*Hypothesis:* the remaining errors are paraphrases where the right chunk is among the 20 candidates but not in the top 5. A cross-encoder reads the question and
the chunk together and can order them better. `ms-marco-MiniLM-L-6-v2` runs on the CPU through ONNX. Exact notation matches stay on top.
*Result:* the best ranking of all iterations, and paraphrases finally improve. The price is the largest latency cost of the work:
median retrieval time grows from about 25 ms to 0.4-0.8 s between runs on a laptop CPU, with p95 around 1.1 s in the latest run. This is slightly above the target and
still small next to 7-11 s of local answer generation. If latency matters more, iteration 3b without the reranker still gives +40%.

### Ablation
After reranking was added, BM25 gives almost nothing: the final system without it is slightly better on dev and slightly worse on test, which
is within the fluctuations. It stays because it is cheap and covers rare words, but the gain comes from the
notation lookup, the chat history and the reranker.

## 6. Is the improvement real?

<!-- AUTO:significance -->
| Metric (test) | Baseline | Final | Uplift | 95% CI of the uplift (paired bootstrap) | whole CI above +30%? |
| --- | --- | --- | --- | --- | --- |
| recall@5 | 0.632 | 0.965 | **+53%** | +30% … +84% | yes |
| mrr | 0.497 | 0.885 | **+78%** | +47% … +122% | yes |
<!-- /AUTO:significance -->

**Robustness to typing noise, test**

<!-- AUTO:noise -->
| Configuration | clean | noisy, mean ± std of 5 seeds | range |
| --- | --- | --- | --- |
| 0 baseline | 0.632 | 0.621 ± 0.020 | 0.590–0.639 |
| 4 + reranker (final) | 0.965 | 0.904 ± 0.023 | 0.875–0.938 |
<!-- /AUTO:noise -->

The uplift is more than ten times larger than the fluctuation between noise seeds. Typos cost the final system more than the baseline, but it stays far ahead.

**Different top-k, test**

<!-- AUTO:topk -->
| Evidence Recall@k (test) | k=1 | k=3 | k=5 | k=10 |
| --- | --- | --- | --- | --- |
| 0 baseline | 0.417 | 0.562 | 0.632 | 0.729 |
| 4 + reranker (final) | 0.819 | 0.951 | 0.965 | 0.986 |
<!-- /AUTO:topk -->

**Dependence on the question mix.** The uplift depends on how many notation and follow-up questions users ask. In this set they are 43% of
the test questions, which is my assumption and not a measured user statistic. The same results re-weighted to other mixes:

<!-- AUTO:mix -->
| Share of notation + follow-up questions | Baseline | Final | Uplift |
| --- | --- | --- | --- |
| 0% | 0.841 | 0.939 | +12% |
| 10% | 0.793 | 0.945 | +19% |
| 20% | 0.744 | 0.951 | +28% |
| 30% | 0.695 | 0.957 | +38% |
| 40% | 0.647 | 0.963 | +49% |
| 50% | 0.598 | 0.970 | +62% |
<!-- /AUTO:mix -->

So the 30% goal holds when at least about a quarter of the questions are of these two types. For a user who never asks them the gain is about 12%.

**Remaining errors.** <!-- AUTO:misses -->
Test questions the final system still misses, fully or partly: `paraphrase-12`, `paraphrase-18`, `multi-08`.
<!-- /AUTO:misses -->

## 7. End-to-end: did the answers get better?

Each test question was answered by the same LLM with the baseline and with the final retrieval. An answer is checked with a regular
expression for the needed fact. This is objective and repeatable, but lenient: a lucky guess also counts.

<!-- AUTO:answers -->
| Configuration | Answer accuracy (1 run) | direct | paraphrase | notation | followup | switch | multi | refusal rate (unanswerable) | p50 answer, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 baseline | **0.583** | 0.92 | 0.60 | 0.44 | 0.27 | 0.50 | 1.00 | 1.00 | 7.3 |
| 4 + reranker (final) | **0.861** | 1.00 | 0.90 | 0.75 | 0.73 | 1.00 | 1.00 | 1.00 | 10.9 |

Uplift **+48%**, 95% CI +26% … +78% (paired bootstrap over questions).
<!-- /AUTO:answers -->

**What this shows**
- Better retrieval reached the user: answer accuracy grew from 0.583 to 0.861. No test question got a worse score, 20 got a better one.
- The primary metric was the right choice. In the baseline run, answers were correct in **87%** of the cases when the evidence was fully retrieved and in
  **11%** when it was not. In the final system the share with evidence is the same, 88%. So the LLM did not get better, it simply gets the fact more often.
- Honesty did not suffer: all 8 unanswerable test questions were still refused. This is a small sample.
- The remaining errors are now mostly the LLM's. In 8 of 10 imperfect answers the evidence was in the prompt, but `llama3.2` (3B) did not use it. For
  example, for "B12" the Caro-Kann document was first in the context, and the model still answered "Réti Opening". The next improvement is therefore a stronger
  LLM, or stating the resolved opening in the prompt, not more retrieval work.

**How certain it is.** This was one run of 80 questions per configuration, because local generation is slow, so the variation between LLM runs was not
measured. The lower end of the interval (+26%) is below 30%. That is why the 30% claim of this report rests on Evidence Recall@5, and the answer accuracy
only confirms the direction.

## 8. Limitations

- The set is small (72 test questions) and was written by the same person who built the system, with LLM help. The intervals are therefore wide. Real
  user logs would be the best next evaluation set.
- The knowledge base has only 77 chunks. With thousands of chunks the in-memory BM25 should move to PostgreSQL full-text search.
- The notation lookup knows only the first moves of an opening, not transpositions, and an ECO code is only as precise as the annotation.
- The follow-up rule looks one question back and knows English pronouns only.
- The results are for the local models. With DIAL models the baseline may be stronger on paraphrases. ECO ranges and follow-ups should still
  fail there, because the query lacks the information, but this was not measured.

## 9. Conclusions

1. Measuring by question type was the most useful step. The average (0.63) hid two types that almost always failed next to one that always worked.
2. The largest gains came from the cheapest techniques: a metadata lookup and one line of chat history, both without extra latency.
3. Standard recipes did not transfer automatically: BM25 alone missed the goal, and LLM query rewriting with a 3B model was slower and less reliable than a
   simple rule.
4. Next steps: collect real questions, repeat the measurements on DIAL models, and calibrate a relevance threshold for unanswerable questions.
