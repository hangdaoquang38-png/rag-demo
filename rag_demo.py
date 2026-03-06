# load and split
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# embedding + FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# retrieve + generate
import requests
# load
loader = TextLoader("test_doc.txt", encoding="utf-8")
documents = loader.load()
print(f"加载了 {len(documents)} 个文档")

# split
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=30,
)
chunks = splitter.split_documents(documents)
print(f"切分了 {len(chunks)} 个 chunk")

for i, chunk in enumerate(chunks):
    print(f"\n--- Chunk {i} ---")
    print(chunk.page_content[:100])

# embeddings: use HuggingFace local model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# build vector store
vectorstore = FAISS.from_documents(chunks, embeddings)
print("向量数据库创建完成")


# 1. 定义检索器
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# 2. 用户问题
query = "DeepSeek-V3 的参数量是多少？"

# 3. 先检索相关文档
docs = retriever.invoke(query)

print("\n检索到的文档片段：")
for i, doc in enumerate(docs):
    print(f"\n--- 检索结果 {i+1} ---")
    print(doc.page_content)

# 4. 拼接上下文
context = "\n\n".join([doc.page_content for doc in docs])

prompt = f"""请严格根据下面提供的资料回答问题，不要编造。

资料：
{context}

问题：{query}

回答："""

# 5. 直接调用 Ollama HTTP API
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
result = response.json()["response"]

print("\n最终回答：")
print(result)