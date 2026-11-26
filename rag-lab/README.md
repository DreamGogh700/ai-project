# RAG 检索优化实验

## 一句话
用自建评测集量化对比三种 RAG 检索方案的召回与排序效果。

## 数据
- 评测集：10 题，存于 data/eval_set.csv
- 四类字段：question 问题 / answer 答案 / relevant_ids 正确片段编号 / type 题型
- answer 字段记录标准答案，用于后续生成端评测；本实验阶段只评检索，暂未使用。
- 三种题型：fact 事实题、multi 多跳题、refuse 拒答题
- 文档：商品评价分类样本集 PDF，切成 v2_0 ~ v2_9 共 10 块

## 方法
1. Baseline：纯向量检索（text-embedding-v3 + Chroma）
2. 混合检索：向量 + BM25（rank-bm25 + jieba 分词），用 RRF 按排名融合。
   向量与 BM25 的分数尺度不同、无法直接相加，RRF 按排名融合（1/(60+rank)）才可比。
3. Rerank：LLM-as-Judge，让 qwen4-max 给每个片段打相关性分再重排

## 结果
评测集共 10 题，其中 8 道有答案题参与 Recall/MRR 计算，
2 道拒答题在检索阶段跳过（其拒答能力将在生成阶段单独评估）。

| 方案 | Recall@5 | MRR |
|---|---|---|
| Baseline 纯向量 | 0.875 | 0.792 |
| + BM25 混合 | 1.000 | 0.629 |
| + Rerank 精排 | 1.000 | 0.781 |

## 两个发现
1. 指标会打架：混合检索把召回拉满，但 BM25 的高频词噪声把 MRR 拖到 0.629。说明召回和排序是两个独立问题。
2. BM25 在"好评几条"这类题上跑偏：它把标注规则章节当成最相关，因为"好评"一词在那里词频最高。

## 局限
- 只有 10 题，0.011 的 MRR 差距没有统计意义，需扩到 100 题才能下严格结论
- Rerank 用 LLM 而非专业 cross-encoder，成本更高、延迟更大
- 测试集来自单一文档，结论的泛化性有限
- 未做并发隔离与权限控制

## 环境
pip install openai chromadb rank-bm25 jieba pymupdf

# 设置百炼密钥（脚本从环境变量读取）
setx DASHSCOPE_API_KEY 你的密钥

注意：脚本中的路径为本地绝对路径，复现时需改成自己的路径。

## 怎么跑
1. rebuild.py：从 PDF 重新切块、向量化，写入 docs_v2
2. evaluate.py：跑 baseline
3. hybrid_eval.py：跑混合检索
4. rerank_eval.py：跑 Rerank 精排
