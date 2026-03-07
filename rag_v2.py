#加载文档
import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import requests
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

#设置环境变量
os.environ["OLLAMA_HOST"] = "http://127.0.0.1:11434"

doc_files = ["test_doc.txt", "llm_knowledge.txt"]

all_documents=[]
for filename in doc_files:
  if os.path.exists(filename):
    loader = TextLoader(filename, encoding="utf-8")
    docs=loader.load()
    all_documents.extend(docs)
    print(f"加载了{filename}，共{len(docs)}个文档")
    #先docs_files定义文档，再定义空列表，再确保位置os.path.exists(filename)的时候再加载，然后.extend进去
    #- `os.path.exists(filename)`：检查文件是否存在
    #- `all_documents.extend(docs)`：把 `docs` 列表里的元素逐个加进 `all_documents`
    #- `extend` vs `append`：`extend` 是把列表里的元素逐个加进去，`append` 是把整个列表当一个元素加进去
  
  #chunk
configs = [
    {"chunk_size": 200, "chunk_overlap": 30},
    {"chunk_size": 500, "chunk_overlap": 50},
    {"chunk_size": 300, "chunk_overlap": 50},
]
for config in configs:
  splitter=RecursiveCharacterTextSplitter(
    chunk_size=config["chunk_size"],
    chunk_overlap=config["chunk_overlap"]
  )
  chunks=splitter.split_documents(all_documents)
  print(f"chunk_size={config['chunk_size']}, overlap={config['chunk_overlap']} → {len(chunks)} 个 chunk")

  #选一组参数建立FAISS向量数据库+检索+qa

splitter=RecursiveCharacterTextSplitter(
  chunk_size=100,
  chunk_overlap=50
)
chunks=splitter.split_documents(all_documents)
print(f"\n最终使用：{len(chunks)} 个 chunk")

embeddings=HuggingFaceEmbeddings(
  model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectorstore=FAISS.from_documents(chunks,embeddings)
print("创建向量库完成")

retriever=vectorstore.as_retriever(
  search_kwargs={"k":5}
)
#定义top-k检索的k值
questions = [
    "什么是 Self-Attention？计算步骤是什么？",
    "GQA 和 MHA 有什么区别？",
    "RAG 的流程是什么？",
    "LoRA 的核心思想是什么？",
    "DeepSeek-V3 用了什么架构？"
]

for query in questions:
  docs=retriever.invoke(query)
  #依据问题唤醒对饮文档
  context = "\n\n".join([doc.page_content for doc in docs])
  prompt = f"""请严格根据下面提供的资料回答问题，不要编造。

资料：
{context}

问题：{query}

回答："""

  response = requests.post(
      "http://127.0.0.1:11434/api/generate",
      json={
          "model": "llama3.2",
          "prompt": prompt,
          "stream": False
      },
      timeout=120
  )
  response.raise_for_status()
  answer = response.json()["response"]

  print(f"\n{'='*50}")
  print(f"问题：{query}")
  print(f"回答：{answer}")