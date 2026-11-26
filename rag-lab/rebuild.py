import re
import fitz
import chromadb
from openai import OpenAI

PDF = "C:/Users/Administrator/PyCharmMiscProject/ai-project/商品评价分类样本集_星野X1降噪耳机.pdf"
DB = "C:/Users/Administrator/PyCharmMiscProject/ai-project/chroma_db"

def clean_pdf_text(text):
    # 捕获组版：中文 + 任意空格/换行 + 中文 → 拼成一个词
    text = re.sub(r"([\u4e00-\u9fa5])[ \t]*\n[ \t]*([\u4e00-\u9fa5])", r"\1\2", text)
    text = text.replace("\r", "")
    return text


def chunk_text(text, size=400):
    sentences = [s for s in re.split(r"(?<=[。！？\n])", text) if s.strip()]
    chunks, current = [], ""
    for s in sentences:
        if len(current) + len(s) > size and current:
            chunks.append(current)
            current = s
        else:
            current += s
    if current:
        chunks.append(current)
    return chunks

doc = fitz.open(PDF)
text = clean_pdf_text("\n".join(pg.get_text() for pg in doc))
chunks = chunk_text(text)

emb = OpenAI(base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")
vectors = []
for i in range(0, len(chunks), 10):
    batch = chunks[i:i + 10]
    res = emb.embeddings.create(model="text-embedding-v3", input=batch)
    vectors.extend([d.embedding for d in res.data])

client = chromadb.PersistentClient(path=DB)
col = client.get_or_create_collection("docs_v2")
col.add(
    ids=[f"v2_{i}" for i in range(len(chunks))],
    documents=chunks,
    embeddings=vectors,
    metadatas=[{"source": "星野X1评价样本集.pdf"}] * len(chunks),
)
print("新库写入", len(chunks), "块")
