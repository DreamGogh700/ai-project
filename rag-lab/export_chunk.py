import chromadb

col = chromadb.PersistentClient(
    path="C:/Users/Administrator/PyCharmMiscProject/ai-project/chroma_db"
).get_collection("docs_v2")

res = col.get()
with open("data/chunks.txt", "w", encoding="utf-8") as f:
    for i, doc in enumerate(res["documents"]):
        f.write(f"{res['ids'][i]} | {doc}\n")
print("导出", len(res["documents"]), "个片段")

