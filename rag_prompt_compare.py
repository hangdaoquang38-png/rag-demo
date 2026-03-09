import requests
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# 1. 加载文档
loader1=TextLoader("test_doc.txt",encoding="utf-8")
loader2 = TextLoader("llm_knowledge.txt", encoding="utf-8")
documents=loader1.load()+loader2.load()
print(f"{len(documents)}")

# 2. 分割文档
splitter = RecursiveCharacterTextSplitter(
  chunk_size=500,
  chunk_overlap=50
)
chunks=splitter.split_documents(documents)
print(f"{len(chunks)}")

# 3. 向量化
embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 4. 存储到FAISS
vectorstore=FAISS.from_documents(chunks,embeddings)

# 5. 检索
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

#用户提问
query = "GQA 和 MHA 有什么区别？"

#检索top-5相关文档
docs=retriever.invoke(query)

for i,doc in enumerate(docs):
  print(f"\n---文档{i+1}---")
  print(doc.page_content)

#拼接上下文（也就是检索出来的资料）
context = "\n\n".join([doc.page_content for doc in docs])

#三种prompt
zero_shot_prompt = f"""请严格根据下面提供的资料回答问题，不要编造。

资料：
{context}

问题：{query}

回答："""

few_shot_prompt = f"""请严格根据下面提供的资料回答问题，不要编造。
请参考下面示例格式回答。

示例：
问题：什么是 LoRA？
回答：
定义：LoRA 是一种参数高效微调方法。
核心思想：冻结原始参数，只训练低秩矩阵。
优点：训练成本低，效果接近全量微调。

资料：
{context}

问题：{query}

回答："""
cot_prompt = f"""请严格根据下面提供的资料回答问题，不要编造。
请先一步一步分析资料中与问题相关的内容，再给出最终结论。

资料：
{context}

问题：{query}

回答："""

prompt_dict={
"zero-shot":  zero_shot_prompt,
"few-shot":  few_shot_prompt,
"cot":  cot_prompt,

}

#测试下面三种prompt：
for prompt_name,prompt in prompt_dict.items():
  print(f"\n{'='*60}")
  print(f"当前测试：{prompt_name}")

  response=requests.post(
   "http://127.0.0.1:11434/api/generate",
        json={
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False
        },
        timeout=120
  )

  response.raise_for_status()

  answer=response.json()["response"]
  print("模型回答：")
  print(answer)


