import chromadb
from openai import OpenAI

LLM_BASE = "https://ws-gh4h67nyonovoikn.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
EMB_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
EMB_MODEL = "text-embedding-v3"
DB_PATH = "C:/Users/Administrator/PyCharmMiscProject/ai-project/chroma_db"

llm = OpenAI(base_url=LLM_BASE)
emb = OpenAI(base_url=EMB_BASE)
col = chromadb.PersistentClient(path=DB_PATH).get_collection("docs")

cases = [
    {"q": "A 类正面好评有多少条？", "keywords": ["7"]},
    {"q": "B 类负面差评有多少条？", "keywords": ["6"]},
    {"q": "C 类中立客观有多少条？", "keywords": ["5"]},
    {"q": "D 类褒贬混合有多少条？", "keywords": ["4"]},
    {"q": "E 类无关内容有多少条？", "keywords": ["5"]},
    {"q": "F 类广告垃圾有多少条？", "keywords": ["3"]},
    {"q": "样本总数是多少条？", "keywords": ["30"]},
    {"q": "这个商品的名称是什么？", "keywords": ["星野"]},
    {"q": "参考价格是多少钱？", "keywords": ["199"]},
    {"q": "这个耳机的电池保修期是多久？", "keywords": ["资料里没有"]},
]

SYSTEM = "只根据文档片段回答。文档里没有的，直接说「资料里没有」。\n\n片段：\n"

def answer(question):
    qv = emb.embeddings.create(model=EMB_MODEL, input=[question]).data[0].embedding
    res = col.query(query_embeddings=[qv], n_results=3)
    context = "\n\n".join(res["documents"][0])
    r = llm.chat.completions.create(
        model="qwen4-max",
        messages=[
            {"role": "system", "content": SYSTEM + context},
            {"role": "user", "content": question},
        ],
        stream=False,
    )
    return r.choices[0].message.content

passed = 0
print("=" * 60)
for i, case in enumerate(cases, 1):
    ans = answer(case["q"])
    ok = all(k in ans for k in case["keywords"])
    passed += ok
    print(f"{i:>2}. {case['q']}")
    print(f"    答：{ans[:100]}")
    print(f"    {'PASS' if ok else 'FAIL'}")
print("=" * 60)
print(f"正确率：{passed}/{len(cases)} = {passed / len(cases):.0%}")
