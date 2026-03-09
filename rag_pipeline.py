import requests
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def load_documents(file_list):
    all_docs = []
    for filepath in file_list:
        loader = TextLoader(filepath, encoding="utf-8")
        docs = loader.load()
        all_docs.extend(docs)
        print(f"加载了 {filepath}，共 {len(docs)} 个文档")
    print(f"总共加载 {len(all_docs)} 个文档")
    return all_docs

def split_documents(documents, chunk_size=300, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(documents)
    print(f"切分为 {len(chunks)} 个 chunk（size={chunk_size}, overlap={chunk_overlap}）")
    return chunks

def build_vectorstore(chunks):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    print("FAISS 向量库创建完成")
    return vectorstore

def retrieve(vectorstore, query, k=5):
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    docs = retriever.invoke(query)
    return docs

def generate_answer(query, context):
    prompt = f"""请严格根据下面提供的资料回答问题，不要编造。

资料：{context}

问题：{query}

回答：
"""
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
    return answer

def rag_pipeline(vectorstore, query, k=3, show_chunks=True):
    docs = retrieve(vectorstore, query, k)
    if show_chunks:
        print(f"\n检索到 {len(docs)} 个相关 chunk：")
        for i, doc in enumerate(docs):
            print(f"  [{i+1}] {doc.page_content[:80]}...")
    context = "\n\n".join([doc.page_content for doc in docs])
    answer = generate_answer(query, context)
    return answer


if __name__ == "__main__":
    # 1. 加载 + 切分
    documents = load_documents(["test_doc.txt", "llm_knowledge.txt"])
    chunks = split_documents(documents, chunk_size=300, chunk_overlap=50)

    # 2. 建向量库
    vectorstore = build_vectorstore(chunks)

    # 3. 批量问答
    questions = [
        "什么是 Self-Attention？计算步骤是什么？",
        "GQA 和 MHA 有什么区别？",
        "RAG 的流程是什么？",
        "LoRA 的核心思想是什么？",
        "DeepSeek-V3 用了什么架构？",
    ]

    for query in questions:
        print(f"\n{'='*60}")
        print(f"问题：{query}")
        answer = rag_pipeline(vectorstore, query, k=3)
        print(f"\n回答：{answer}")


