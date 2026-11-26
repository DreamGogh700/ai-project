import csv
import chromadb
from openai import OpenAI

EMB_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
EMB_MODEL = "text-embedding-v3"
DB = "C:/Users/Administrator/PyCharmMiscProject/ai-project/chroma_db"
EVAL = "C:/Users/Administrator/PyCharmMiscProject/ai-project/rag-lab/data/eval_set.csv"
TOP_K = 5

emb = OpenAI(base_url=EMB_BASE)
col = chromadb.PersistentClient(path=DB).get_collection("docs_v2")

cases = []
with open(EVAL, encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        raw = row["relevant_ids"].strip()
        if raw in ("", "<null>", "null"):
            raw = ""
        cases.append({
            "q": row["question"].strip(),
            "relevant": raw.split("|") if raw else [],
            "type": row["type"].strip(),
        })

print("读入", len(cases), "题")

recalls, mrrs = [], []
for c in cases:
    qv = emb.embeddings.create(model=EMB_MODEL, input=[c["q"]]).data[0].embedding
    res = col.query(query_embeddings=[qv], n_results=TOP_K)
    got = res["ids"][0]
    rel = c["relevant"]
    if rel:
        recall = len(set(got) & set(rel)) / len(rel)
        rank = next((i + 1 for i, g in enumerate(got) if g in rel), None)
        mrr = 1 / rank if rank else 0
    else:
        recall = mrr = None
    recalls.append(recall)
    mrrs.append(mrr)
    flag = "拒答题" if recall is None else f"Recall={recall:.2f} MRR={mrr:.2f}"
    print(f"{c['q'][:18]:<20} {flag}  召回={got[:3]}")

valid = [(r, m) for r, m in zip(recalls, mrrs) if r is not None]
print("=" * 60)
print(f"有答案题 {len(valid)} 道")
print(f"Recall@{TOP_K} = {sum(r for r, _ in valid) / len(valid):.3f}")
print(f"MRR = {sum(m for _, m in valid) / len(valid):.3f}")
