# cordis-rag

Retrieval evaluation for question answering over EU Horizon Europe (CORDIS)
project abstracts. The goal is a careful measurement of retrieval quality, not
a chatbot demo.

**Status:** the retrieval evaluation is complete: BM25, dense, hybrid (RRF),
cross-encoder rerank, a chunking grid, a pgvector check and one frozen test
run. Answer generation and faithfulness evaluation, and an API, were **not
built** (see "Not done").

## Results

Frozen system, test split (58 questions, run once):

| Method | hit@1 | hit@3 | hit@10 | MRR@10 |
|---|---|---|---|---|
| BM25 | 0.897 | 0.983 | 1.000 | 0.935 |
| Dense (bge-small-en-v1.5) | 0.879 | 0.948 | 0.948 | 0.911 |
| **Hybrid (RRF, k=60)** | **0.914** | **1.000** | **1.000** | **0.954** |

Paired bootstrap differences in MRR@10 (hybrid minus baseline):

| Comparison | Test (n=58) | Dev (n=38) |
|---|---|---|
| vs BM25 | +0.019, CI (-0.034, +0.075) | +0.061, CI (+0.011, +0.131) |
| vs dense | +0.043, CI (+0.003, +0.083) | +0.084, CI (+0.027, +0.151) |

**Reading:** hybrid is best on every metric, but the gain over BM25 is within
the noise on test (the CI includes 0), and it did not replicate the dev result.
The gain over dense is weakly supported (the CI lower bound is 0.003). The
safe claim is that hybrid matches or beats both baselines.

### Dev results at the selected configuration (n=38)

| Method | hit@1 | hit@3 | hit@10 | MRR@10 |
|---|---|---|---|---|
| BM25 | 0.842 | 0.947 | 0.974 | 0.891 |
| Dense | 0.789 | 0.974 | 0.974 | 0.868 |
| Hybrid | 0.921 | 0.974 | 1.000 | 0.953 |
| Hybrid + rerank (N=25) | 0.947 | 0.974 | 0.974 | 0.956 |

**Rerank:** a cross-encoder (ms-marco-MiniLM-L-6-v2) gave no confirmed gain: at
400/0 the MRR difference was +0.004 (CI -0.050, +0.053), and at 200/50 it was
+0.022 (CI -0.026, +0.082). It is not part of the frozen system. The 200/50 run
reranked about 40 projects (48 chunks), not the 25 planned.

**Chunking grid** (hybrid MRR@10 on dev, chunks by words, size/overlap):
400/0 0.953, 200/50 0.943, 128/0 0.943, 200/40 0.932, 128/32 0.923,
64/0 0.917, 200/0 0.906, 64/16 0.899. Hybrid beat BM25 and dense in all
configurations. With 38 questions the configurations cannot be separated with
confidence: the paired CIs against 200/40 all include or touch 0, and three
runs of the same chunk size (200) differ by 0.037. 400/0 was chosen by a rule
fixed in advance (ties go to fewer chunks); it is about one chunk per abstract.

## Method

- **Data:** a sample of 8,000 CORDIS Horizon Europe projects (seed 42). Only
  the `objective` text is retrievable; titles and keywords are excluded to
  avoid leakage.
- **Questions:** 96 questions with one gold project each, split by project into
  38 dev / 58 test. Everything was tuned on dev only.
- **Retrieval:** BM25; dense with bge-small-en-v1.5 (query prefix as
  recommended by its model card); hybrid with reciprocal rank fusion (k=60).
  Chunk rankings are collapsed to project rankings before scoring.
- **Discipline:** the final system was fixed in a commit (`aebf441`) before the
  test run. The test split ran once (`483b37d`). The results logger records the
  git hash and a dirty-tree flag, and refuses a second test row for the same
  method and config.
- **pgvector:** exact cosine search in PostgreSQL matches the numpy
  rankings (38/38 questions for top-1, top-51 set and order), and the full
  hybrid through Postgres gives identical rankings. No approximate index
  (HNSW/IVFFlat) was tested.

## Controls

Shuffled-gold controls score near zero (0.0 on dev; 0.034 on test, i.e. 2 of
58 questions, consistent with a few questions keeping their own gold label
after shuffling). A random candidate order is far worse than any system, and
the shuffled-query control for pgvector parity fails as it should.

## Limitations

- The questions were generated with a 7B model, then partly rewritten by hand.
  They share a lot of wording with the abstracts, which favours BM25.
  BM25 scored higher on test than on dev.
- Coordination and event projects are under-represented.
- Near-duplicate project pairs were kept in the index on purpose. One
  question (quantum dots) is missed by all systems; whether its abstract
  contains the answer was not checked.
- Some abstracts have glued words or start mid-sentence; the frequency was
  not measured.
- The configuration was chosen on dev, and many comparisons used the same 38
  questions, so dev numbers are optimistic. Both test sets are small.

## Reproduce

Python with CPU-only torch (see `requirements.txt`). The data and embeddings
are git-ignored and not redistributed; CORDIS data comes from the EU Open Data
Portal, so check its terms.

```bash
pip install -r requirements.txt
# TODO: add the data preparation command that creates data/processed/projects.parquet
python -m scripts.embed_chunks 400 0        # cache embeddings
python -m scripts.run_grid                  # chunking grid on dev
python -m scripts.run_final                 # frozen system on dev (regression check)
python -m scripts.run_final --test --allow-test --log   # test, once only
docker compose up -d                        # PostgreSQL + pgvector (needs .env, see .env.example)
python -m scripts.pg_load 400 0 && python -m scripts.pg_parity && python -m scripts.pg_hybrid
```

## Not done

- Answer generation and faithfulness evaluation. `scripts/gen_answers.py` is an
  unfinished draft that never completed a run. The local 7B model needed
  minutes per answer on the CPU-only machine used for this work.
- The FastAPI service.

## Layout

`src/cordis_rag/` chunking, retrieval, metrics, results logger.
`scripts/` experiments. `eval_data/` the frozen questions.
`results/results.csv` every logged run.
