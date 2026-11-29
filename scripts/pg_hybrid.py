import json, numpy as np, pandas as pd, psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer
from src.cordis_rag.eval.metrics import summarize
from src.cordis_rag.retrieval.hybrid import Index, PREFIX, rank_all

SIZE, OV, K_RRF = 400, 0, 60
table = f"chunks_{SIZE}_{OV}"
df = pd.read_parquet("data/processed/projects.parquet")
qs = [json.loads(l) for l in open("eval_data/eval_dev.jsonl")]
questions, golds = [q["question"] for q in qs], [q["project_id"] for q in qs]
m = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
Q = m.encode([PREFIX + q for q in questions], normalize_embeddings=True).astype(np.float32)
ix = Index(df, SIZE, OV)
env = dict(l.strip().split("=", 1) for l in open(".env") if "=" in l)
conn = psycopg.connect(host="localhost", port=5433, dbname=env["POSTGRES_DB"],
                       user=env["POSTGRES_USER"], password=env["POSTGRES_PASSWORD"])
register_vector(conn)
cur = conn.cursor()

def pg_dense(Qm):
    out = []
    for v in Qm:
        cur.execute(f"SELECT chunk_id, 1 - (emb <=> %s) FROM {table} ORDER BY emb <=> %s, pos LIMIT {ix.depth}", (v, v))
        out.append([(c, ix.pid_of[c], float(s)) for c, s in cur.fetchall()])
    return out

bm_h = ix.bm25_hits(questions)
hy_np = ix.hybrid_hits(bm_h, ix.dense_hits(Q), K_RRF)
hy_pg = ix.hybrid_hits(bm_h, pg_dense(Q), K_RRF)
rng = np.random.default_rng(0)
hy_sh = ix.hybrid_hits(bm_h, pg_dense(Q[rng.permutation(len(Q))]), K_RRF)

for name, h in (("numpy hybrid", hy_np), ("pg hybrid", hy_pg), ("pg shuffled (ctrl)", hy_sh)):
    print(f"{name:19s}", {a: round(b, 3) for a, b in summarize(rank_all(h, golds)).items()})
same = sum([c for c, _, _ in a] == [c for c, _, _ in b] for a, b in zip(hy_np, hy_pg))
top10 = sum([c for c, _, _ in a[:10]] == [c for c, _, _ in b[:10]] for a, b in zip(hy_np, hy_pg))
print(f"identical full ranking {same}/{len(qs)}  identical top-10 {top10}/{len(qs)}")
