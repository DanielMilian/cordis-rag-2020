import sys, json, urllib.request, numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer
from src.cordis_rag.retrieval.hybrid import Index, PREFIX

SIZE, OV, K_RRF, TOPK = 400, 0, 60, 3
MODEL, NUM_CTX, NUM_PREDICT = "qwen2.5-7b-2k", 2048, 200
NOGOLD = "--nogold" in sys.argv
LIM = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else None
split = "dev"
SYS = ("Answer the question using ONLY the numbered context passages. "
       "Reply in 1-3 short sentences and cite passage numbers like [1]. "
       "If the passages do not contain the answer, reply exactly: NOT IN CONTEXT.")

def build(q, texts):
    ctx = "\n\n".join(f"[{i + 1}] {t}" for i, t in enumerate(texts))
    return f"Context:\n{ctx}\n\nQuestion: {q}\nAnswer:"

def chat(prompt):
    body = {"model": MODEL, "system": SYS, "prompt": prompt, "stream": False,
            "options": {"num_ctx": NUM_CTX, "num_predict": NUM_PREDICT, "temperature": 0, "seed": 0}}
    req = urllib.request.Request("http://localhost:11434/api/generate",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))

df = pd.read_parquet("data/processed/projects.parquet")
qs = [json.loads(l) for l in open(f"eval_data/eval_{split}.jsonl")][:LIM]
questions = [q["question"] for q in qs]
m = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
Q = m.encode([PREFIX + x for x in questions], normalize_embeddings=True)
ix = Index(df, SIZE, OV)
hy = ix.hybrid_hits(ix.bm25_hits(questions), ix.dense_hits(Q), K_RRF)
name = f"runs/answers_{split}{'_nogold' if NOGOLD else ''}.jsonl"
rows = []
for q, h in zip(qs, hy):
    seen, picks = set(), []
    for c, p, _ in h:
        if p in seen or (NOGOLD and p == q["project_id"]):
            continue
        seen.add(p)
        picks.append(c)
        if len(picks) == TOPK:
            break
    texts = [ix.text_of[c] for c in picks]
    r = chat(build(q["question"], texts))
    rows.append({"question": q["question"], "gold": q["project_id"], "ctx_chunks": picks,
                 "ctx_projects": [ix.pid_of[c] for c in picks], "ctx_words": sum(len(t.split()) for t in texts),
                 "answer": r["response"].strip(), "prompt_tokens": r["prompt_eval_count"],
                 "gen_tokens": r["eval_count"], "done": r.get("done_reason")})
with open(name, "w") as fh:
    for x in rows:
        fh.write(json.dumps(x) + "\n")
pt = [x["prompt_tokens"] for x in rows]
print(name, "n =", len(rows), "| prompt tokens min/max:", min(pt), max(pt),
      "| over budget:", sum(p + NUM_PREDICT > NUM_CTX for p in pt),
      "| cut at length:", sum(x["done"] == "length" for x in rows),
      "| gold in context:", sum(x["gold"] in x["ctx_projects"] for x in rows))
