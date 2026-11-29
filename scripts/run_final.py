import sys, json, subprocess, numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer
from src.cordis_rag.eval.metrics import summarize, paired_bootstrap
from src.cordis_rag.eval.results import log_result, check_split
from src.cordis_rag.retrieval.hybrid import Index, PREFIX, rank_all

SIZE, OV, K_RRF, DEPTH, N_CHUNKS = 400, 0, 60, 51, 8007
FREEZE = "aebf441"
TEST, ALLOW, LOGGING = "--test" in sys.argv, "--allow-test" in sys.argv, "--log" in sys.argv
split = "test" if TEST else "dev"
M_BM, M_DE, M_HY = "bm25", "dense-bge-small", "hybrid-rrf"
LOG = [(M_BM, f"depth={DEPTH}"), (M_DE, f"prefix=yes depth={DEPTH}"),
       (M_HY, f"bge-small+bm25 prefix=yes k={K_RRF} depth={DEPTH}")]

def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()

if LOGGING and not TEST:
    sys.exit("--log is only for the test run; dev rows already exist")
if TEST:
    if not LOGGING:
        sys.exit("test run must use --log (never see test numbers without recording them)")
    for mm, cc in LOG:
        check_split("test", mm, cc, SIZE, OV, ALLOW)
    if git("status", "--porcelain", "--", ".", ":!results"):
        sys.exit("dirty tree: commit first")
    if subprocess.run(["git", "merge-base", "--is-ancestor", FREEZE, "HEAD"]).returncode != 0:
        sys.exit("HEAD is not a descendant of the freeze commit")
    if git("diff", "--name-only", FREEZE, "HEAD", "--", "src", "eval_data"):
        sys.exit("src/ or eval_data/ changed since the freeze commit")

df = pd.read_parquet("data/processed/projects.parquet")
qs = [json.loads(l) for l in open(f"eval_data/eval_{split}.jsonl")]
questions, golds = [q["question"] for q in qs], [q["project_id"] for q in qs]
print(split, "questions:", len(qs))
m = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
Q = m.encode([PREFIX + q for q in questions], normalize_embeddings=True)
ix = Index(df, SIZE, OV)
assert ix.depth == DEPTH and len(ix.ch) == N_CHUNKS, (ix.depth, len(ix.ch))
bm_h, de_h = ix.bm25_hits(questions), ix.dense_hits(Q)
hy_h = ix.hybrid_hits(bm_h, de_h, K_RRF)
R = {M_BM: rank_all(bm_h, golds), M_DE: rank_all(de_h, golds), M_HY: rank_all(hy_h, golds)}
for name, r in R.items():
    print(f"{name:16s}", {a: round(b, 3) for a, b in summarize(r).items()})
rng = np.random.default_rng(0)
ctrl = rank_all(hy_h, [golds[i] for i in rng.permutation(len(golds))])
print("control (shuffled gold)", {a: round(b, 3) for a, b in summarize(ctrl).items()})
mrr = lambda r: summarize(r)["mrr@10"]
for name in (M_BM, M_DE):
    d, lo, hi = paired_bootstrap(R[name], R[M_HY], mrr)
    print(f"hybrid - {name} mrr@10: {d:+.3f} CI=({lo:+.3f}, {hi:+.3f})")
if not TEST:
    s = summarize(R[M_HY])
    assert abs(s["hit@1"] - 0.921) < 1e-3 and abs(s["mrr@10"] - 0.953) < 1e-3, "dev regression failed"
    print("dev regression OK")
if LOGGING:
    for mm, cc in LOG:
        log_result(mm, cc, SIZE, OV, split, len(qs), summarize(R[mm]), allow_test=ALLOW)
    print("logged test rows")
