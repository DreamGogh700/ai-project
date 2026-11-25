import io
import streamlit as st
from openai import OpenAI
import chromadb

LLM_BASE = "https://ws-gh4h67nyonovoikn.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
EMB_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
EMB_MODEL = "text-embedding-v3"
CHUNK_SIZE, CHUNK_OVERLAP, TOP_K, MAX_TURNS = 400, 80, 3, 4

llm = OpenAI(base_url=LLM_BASE)
emb = OpenAI(base_url=EMB_BASE)

st.set_page_config(page_title="知识库助手 Pro", page_icon="📚", layout="wide")
st.title("📚 知识库助手 Pro")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "collection" not in st.session_state:
    st.session_state.collection = chromadb.PersistentClient(
        path="C:/Users/Administrator/PyCharmMiscProject/ai-project/chroma_db"
    ).get_or_create_collection("docs")
if "indexed" not in st.session_state:
    st.session_state.indexed = []

col = st.session_state.collection

def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    out, start = [], 0
    while start < len(text):
        out.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return out

def parse_file(file):
    name = file.name.lower()
    if name.endswith((".txt", ".md")):
        return file.read().decode("utf-8", errors="ignore")
    if name.endswith(".pdf"):
        import fitz
        doc = fitz.open(stream=file.read(), filetype="pdf")
        text = "\n".join(pg.get_text() for pg in doc)
        if not text.strip():
            raise ValueError("这是扫描件，文字层为空，需要 OCR")
        return text
    if name.endswith(".docx"):
        from docx import Document
        return "\n".join(p.text for p in Document(io.BytesIO(file.read())).paragraphs)
    return ""

def index_file(file):
    chunks = chunk_text(parse_file(file))
    all_vecs = []
    for i in range(0, len(chunks), 10):
        batch = chunks[i:i + 10]
        vecs = emb.embeddings.create(model=EMB_MODEL, input=batch).data
        all_vecs.extend(v.embedding for v in vecs)
    col.add(
        ids=[f"{file.name}_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=all_vecs,
        metadatas=[{"source": file.name}] * len(chunks),
    )
    return len(chunks)


def retrieve(query, k=TOP_K):
    qv = emb.embeddings.create(model=EMB_MODEL, input=[query]).data[0].embedding
    res = col.query(query_embeddings=[qv], n_results=k)
    docs = res["documents"][0] if res["documents"] else []
    sources = list(dict.fromkeys(m["source"] for m in res["metadatas"][0])) if docs else []
    return "\n\n---\n\n".join(docs), sources

with st.sidebar:
    st.header("📁 文档管理")
    files = st.file_uploader("TXT / MD / PDF / Word，可多选",
                             type=["txt", "md", "pdf", "docx"], accept_multiple_files=True)
    if files:
        for f in files:
            if f.name not in st.session_state.indexed:
                try:
                    n = index_file(f)
                    st.session_state.indexed.append(f.name)
                    st.success(f"✓ {f.name}：{n} 片段")
                except Exception as e:
                    st.error(f"✗ {f.name}：{e}")
    st.caption(f"向量库共 {col.count()} 个片段")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

q = st.chat_input("问点什么...")
if q:
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.write(q)

    context, sources = retrieve(q)
    with st.chat_message("assistant"):
        st.caption("📎 来源：" + ("、".join(sources) if sources else "无匹配片段"))
        system = "只根据文档片段回答，文档里没有就说「资料里没有」。\n\n片段：\n" + (context or "（空）")
        history = st.session_state.messages[-MAX_TURNS * 2:]
        messages = [{"role": "system", "content": system}] + history

        box = st.empty()
        answer = ""
        for chunk in llm.chat.completions.create(model="qwen4-max", messages=messages, stream=True):
            if chunk.choices and chunk.choices[0].delta.content:
                answer += chunk.choices[0].delta.content
                box.write(answer + "▌")
        box.write(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
