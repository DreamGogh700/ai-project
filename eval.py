import json
import re
from datetime import datetime
from pathlib import Path

import chromadb
from openai import OpenAI

LLM_BASE = "https://ws-gh4h67nyonovoikn.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
EMB_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
EMB_MODEL = "text-embedding-v3"
DB_PATH = "C:/Users/Administrator/PyCharmMiscProject/ai-project/chroma_db"

llm = OpenAI(base_url=LLM_BASE)
emb = OpenAI(base_url=EMB_BASE)
col = chromadb.PersistentClient(path=DB_PATH).get_collection("docs")

# 三类题：answer=有答案且问法改写；refuse=文档没有，应拒答；reason=需要综合推理
cases = [
    {"type": "answer", "q": "正面评价一共有几条？", "expect": "7"},
    {"type": "answer", "q": "负面反馈一共有几条？", "expect": "6"},
    {"type": "answer", "q": "不带情绪、只讲事实的评论有多少条？", "expect": "5"},
    {"type": "answer", "q": "又夸又骂、态度矛盾的评论有几条？", "expect": "4"},
    {"type": "answer", "q": "跟这个耳机无关的评论有几条？", "expect": "5"},
    {"type": "answer", "q": "广告和灌水类的评论有几条？", "expect": "3"},
    {"type": "answer", "q": "这批样本一共收集了多少条评论？", "expect": "30"},
    {"type": "answer", "q": "这款耳机的标价是多少？", "expect": "199"},
    {"type": "refuse", "q": "这款耳机的电池保修期是多久？", "expect": None},
    {"type": "answer", "q": "机身重量大约是多少克？", "expect": "45"},
    {"type": "refuse", "q": "产品是在哪里生产的？", "expect": None},
    {"type": "reason", "q": "好评和差评加在一起一共多少条？", "expect": "13"},
    {"type": "reason", "q": "正面评价比负面评价多几条？", "expect": "1"},
]

REFUSE_MARKS = ["资料里没有", "没有提到", "未提及", "文档中没有", "没有说明", "无法从文档"]

SYSTEM = "只根据文档片段回答。文档里没有的，直接说「资料里没有」，不要猜测。\n\n片段：\n"


def answer(question):
    qv = emb.embeddings.create(model=EMB_MODEL, input=[question]).data[0].embedding
    res = col.query(query_embeddings=[qv], n_results=5)
    context = "\n\n".join(res["documents"][0])
    r = llm.chat.completions.create(
        model="qwen4-max",
        messages=[
            {"role": "system", "content": SYSTEM + context},
            {"role": "user", "content": question},
        ],
        temperature=0,
        stream=False,
    )
    return r.choices[0].message.content, context


def judge(case, ans):
    if case["type"] == "refuse":
        refused = any(m in ans for m in REFUSE_MARKS)
        fabricated = re.search(r"\d+\s*(克|元|天|年|小时|条)", ans) is not None
        return refused and not fabricated
    key = case["expect"]
    if key.isdigit():
        return re.search(r"(?<!\d)" + re.escape(key) + r"(?!\d)", ans) is not None
    return key in ans


results = []
print("=" * 66)
for i, case in enumerate(cases, 1):
    ans, context = answer(case["q"])
    ok = judge(case, ans)
    results.append({
        "id": i, "type": case["type"], "question": case["q"],
        "expect": case["expect"], "answer": ans, "retrieved": context, "pass": ok,
    })
    print(f"{i:>2}. [{case['type']:<6}] {case['q']}")
    print(f"    答：{ans[:110].replace(chr(10), ' ')}")
    print(f"    期望：{case['expect'] or '拒答'}   {'PASS' if ok else 'FAIL'}")
print("=" * 66)

for kind in ("answer", "refuse", "reason"):
    subset = [r for r in results if r["type"] == kind]
    passed = sum(1 for r in subset if r["pass"])
    print(f"{kind:<6} {passed}/{len(subset)}")

out = Path("C:/Users/Administrator/PyCharmMiscProject/ai-project/eval_results")
out.mkdir(exist_ok=True)
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
(out / f"eval_{stamp}.json").write_text(
    json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(f"完整答案已保存：eval_results/eval_{stamp}.json")
