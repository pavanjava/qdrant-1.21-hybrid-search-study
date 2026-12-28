# Qdrant 1.21 hybrid search: does reading less lose anything that matters?

Qdrant measures its speed-ups against exact search. This study measures them against **human relevance
judgements**: when a setting reads less, are the documents it loses ones that mattered?

**Data:** TREC-COVID (BEIR), 171,332 documents, 50 queries. **Server:** Qdrant 1.21.0, one shard, 8 segments.
**Dense:** `google/embeddinggemma-2`. **Sparse:** `ibm-granite/granite-embedding-30m-sparse`.

## Results

| Experiment | Question | Answer |
|---|---|---|
| **E1** `max_sparse_dims` | Are the results lost by cutting relevant? | Many are, but down to 32 terms nDCG@10 shows no clear change. |
| **E2** `rescoring_strategy` | How much is saved, and does quality drop? | `by_shard` reads 57–67% less from disk (cold, dense) with no meaningful top-10 loss. |
| **E3** `with_prefetch_scores` | Which branch lost a relevant document? | Sparse 177, fusion 10, truncation 7, dense 0 (194 losses across all settings). |

![Final verdict for the three experiments](docs/verdict.png)

## E1: cutting sparse query terms

Quality holds down to a cap of 32 and falls at 16 and 8. Only sparse search at cap 8 is clearly worse.

![nDCG@10 and recall@100 by max_sparse_dims](results/p6/e1_quality.png)

More than half of the documents dropped from the top 10 were relevant at caps 32, 16 and 8.

![Documents lost from the top 10, by judgement](results/p6/e1_lost.png)

## E2: rescoring per shard instead of per segment

Far fewer cold disk reads, the same nDCG@10, and no consistent change in warm latency.

![by_segment against by_shard](results/p6/e2_rescoring.png)

## E3: where the relevant documents were lost

E1 changes only the sparse branch, so sparse dominating is expected. Fusion and truncation are the
informative cases. E2 lost no relevant document.

![Causes of lost relevant documents](results/p6/e3_causes.png)

## Run it

You need Python 3.14, [uv](https://docs.astral.sh/uv/), Docker and a Qdrant 1.21.x container.

> **Warning:** the cold runs in P4 restart the Qdrant container many times and clear the Docker VM's page cache
> using a privileged container. Do not point this at a Qdrant instance that others depend on.

```bash
git clone https://github.com/pavanjava/qdrant-1.21-hybrid-search-study.git
```

```bash
cd qdrant-1.21-hybrid-search-study
```

```bash
UV_PROJECT_ENVIRONMENT=venv uv sync
```

```bash
cp .env.example .env
```

In `.env`, set `QDRANT_URL`, `QDRANT_API_KEY` and `QDRANT_CONTAINER`. `DEVICE=mps` is for Apple Silicon;
change it on other hardware. Only collections prefixed `hs121_` are created or changed.

```bash
venv/bin/python main.py --phase all
```

On an M1 Pro with 16 GB, encoding and ingestion took about 3.5 hours; the experiments are extra.

| Phase | What it does |
|---|---|
| `p0` | Checks that the Qdrant features behave as expected |
| `p1` | Encodes the corpus and builds the collection |
| `p2` | Baseline, with a sanity check against the published nDCG@10 |
| `p3` | E1 |
| `p4` | E2, warm and cold |
| `p5` | E3 |
| `p6` | Builds the report from `results/` |

## What is in the repo

- `main.py`, `settings.py`, `src/`: the code, one class per file
- `results/`: per-query results and summaries for every phase
- [`results/p6/report.md`](results/p6/report.md): full tables (`report.html` beside it is the same as a web page)

## Limits

- 50 queries from one domain: the findings are indicative, not universal.
- An interval that includes zero is not proof of no loss.
- Cold runs were on Docker Desktop for macOS, so cold latency is weak evidence.
- Unjudged documents count as not relevant.
