import csv
import jieba          # 中文分词，PyCharm 里装一下（下面说）
import chromadb
from openai import OpenAI
from rank_bm25 import BM25Okapi

EMB_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
EMB_MODEL = "text-embedding-v3"
DB = "C:/Users/Administrator/PyCharmMiscProject/ai-project/chroma_db"
EVAL = "C:/Users/Administrator/PyCharmMiscProject/ai-project/rag-lab/data/eval_set.csv"

emb = OpenAI(base_url=EMB_BASE)
col = chromadb.PersistentClient(path=DB).get_collection("docs_v2")

# 取出所有片段，建 BM25 索引
res = col.get()
doc_texts = res["documents"]
doc_ids = res["ids"]
bm25 = BM25Okapi([list(jieba.cut(t)) for t in doc_texts])

cases = []
with open(EVAL, encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        raw = row["relevant_ids"].strip()
        cases.append({
            "q": row["question"].strip(),
            "relevant": raw.split("|") if raw and raw != "<null>" else [],
        })

recalls,mrrs = [],[]
for c in cases:
    if not c["relevant"]:
        continue
    # 向量检索
    qv = emb.embeddings.create(model=EMB_MODEL, input=[c["q"]]).data[0].embedding
    vec_res = col.query(query_embeddings=[qv], n_results=5)
    vec_ids = vec_res["ids"][0]

    # BM25 检索
    tokens = list(jieba.cut(c["q"]))
    scores = bm25.get_scores(tokens)
    bm_ids = [doc_ids[i] for i in sorted(range(len(scores)), key=lambda x: -scores[x])[:5]]

    # 融合：RRF 倒数排名融合
    fused = {}
    for rank, did in enumerate(vec_ids, 1):
        fused[did] = fused.get(did, 0) + 1 / (60 + rank)
    for rank, did in enumerate(bm_ids, 1):
        fused[did] = fused.get(did, 0) + 1 / (60 + rank)
    final_ids = [did for did, _ in sorted(fused.items(), key=lambda x: -x[1])[:5]]

    recall = len(set(final_ids) & set(c["relevant"])) / len(c["relevant"])
    rank = next((i + 1 for i, did in enumerate(final_ids) if did in c["relevant"]), None)
    mrr = 1 / rank if rank else 0
    recalls.append(recall)
    mrrs.append(mrr)
    print(f"{c['q'][:18]:<20} Recall={recall:.2f} MRR={mrr:.2f}  正确片段排第{rank or '-'}位")

print("=" * 60)
print(f"混合检索 Recall@5 = {sum(recalls) / len(recalls):.3f}")
print(f"混合检索 MRR = {sum(mrrs) / len(mrrs):.3f}")
