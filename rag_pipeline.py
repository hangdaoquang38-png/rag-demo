# -*- coding: utf-8 -*-
"""
RAG Pipeline：加载文档 → 切分 → 向量库 → 检索（可选 metadata 过滤）→ 可选 rerank → 生成回答
依赖：pip install langchain-community langchain-text-splitters langchain-huggingface faiss-cpu FlagEmbedding requests
"""
import os
import requests
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from FlagEmbedding import FlagReranker


def load_documents(file_list):
    """加载多个文本文件，并为每个文档添加 file_name 元数据（便于后续 metadata filter）。"""
    all_docs = []
    for filepath in file_list:
        loader = TextLoader(filepath, encoding="utf-8")
        docs = loader.load()
        for d in docs:
            d.metadata["file_name"] = os.path.basename(filepath)
        all_docs.extend(docs)
        print(f"加载了 {filepath}，共 {len(docs)} 个文档")
    print(f"总共加载 {len(all_docs)} 个文档")
    return all_docs


def split_documents(documents, chunk_size=300, chunk_overlap=50):
    """切分文档为 chunk，保留原有 metadata（含 file_name）。"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(documents)
    print(f"切分为 {len(chunks)} 个 chunk（size={chunk_size}, overlap={chunk_overlap}）")
    return chunks


def build_vectorstore(chunks):
    """建立 FAISS 向量库。"""
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    print("FAISS 向量库创建完成")
    return vectorstore


def retrieve(vectorstore, query, k=5, metadata_filter={"file_name":"test_doc.txt"}):
    """
    从向量库检索 top-k 文档。
    :param vectorstore: FAISS 向量库
    :param query: 用户问题
    :param k: 返回数量
    :param metadata_filter: 可选，dict，例如 {"file_name": "llm_knowledge.txt"}，只检索该文件来源的 chunk
    """
    if metadata_filter is not None:
        try:
            docs = vectorstore.similarity_search(query, k=k, filter=metadata_filter)
        except TypeError:
            # 部分版本 FAISS 不支持 filter，则先多取再在内存中过滤
            docs = vectorstore.similarity_search(query, k=min(k * 3, 50))
            docs = [d for d in docs if all(d.metadata.get(key) == val for key, val in metadata_filter.items())][:k]
            #metadata_filter是dict，items()得到key-value
            #d.metadata.get(key)取该文档在 key 上的值；
            
    else:
        docs = vectorstore.similarity_search(query, k=k)
    return docs


def rerank_with_bge(query, docs, reranker, top_k=3, normalize=True):
    """
    使用 BGE-Reranker 对检索结果精排，返回 top_k 个文档。
    :param query: 用户问题
    :param docs: 检索到的文档列表（LangChain Document）
    :param reranker: FlagReranker 实例
    :param top_k: 精排后保留数量
    :param normalize: 是否将分数归一化到 0-1
    """
    if not docs:
        return []
    pairs = [[query, doc.page_content] for doc in docs]
    # 先创建 (query, document) 输入对
    scores = reranker.compute_score(pairs, normalize=normalize)
    if isinstance(scores, (int, float)):
        scores = [scores]
    scored_docs = list(zip(docs, scores))
    scored_docs.sort(key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in scored_docs[:top_k]]

def get_reranker(device="cpu", use_fp16=False, model_name="BAAI/bge-reranker-base"):
    """
    创建 BGE-Reranker 实例。
    :param device: "cpu" 或 "cuda:0"
    :param use_fp16: GPU 上可用 True 加速
    :param model_name: 模型名，如 BAAI/bge-reranker-base / BAAI/bge-reranker-large
    """
    devices = [device]
    reranker = FlagReranker(model_name, devices=devices, use_fp16=use_fp16)
    print(f"Reranker 已加载: {model_name} (device={device})")
    return reranker


def generate_answer(query, context):
    """调用 Ollama 生成回答。"""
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
    return response.json()["response"]


def rag_pipeline(
    vectorstore,
    query,
    k=3,
    show_chunks=True,
    use_rerank=False,
    reranker=None,
    k_retrieve=10,
    metadata_filter=None,
):
    """
    完整 RAG 流程：检索（可选 metadata 过滤）→ 可选 rerank → 拼接 context → 生成回答。
    :param use_rerank: 是否使用 BGE rerank
    :param reranker: use_rerank=True 时传入 FlagReranker 实例
    :param k_retrieve: 使用 rerank 时先检索的候选数量
    :param metadata_filter: 检索时的 metadata 过滤，如 {"file_name": "llm_knowledge.txt"}
    """
    if use_rerank and reranker is not None:
        docs = retrieve(vectorstore, query, k=k_retrieve, metadata_filter=metadata_filter)
        docs = rerank_with_bge(query, docs, reranker, top_k=k, normalize=True)
    else:
        docs = retrieve(vectorstore, query, k=k, metadata_filter=metadata_filter)

    if show_chunks:
        print(f"\n检索到 {len(docs)} 个相关 chunk：")
        for i, doc in enumerate(docs):
            src = doc.metadata.get("file_name", "")
            print(f"  [{i+1}] ({src}) {doc.page_content[:80]}...")
    context = "\n\n".join([doc.page_content for doc in docs])
    answer = generate_answer(query, context)
    return answer


if __name__ == "__main__":
    # ---------- 1. 加载 + 切分 ----------
    file_list = ["test_doc.txt", "llm_knowledge.txt"]
    documents = load_documents(file_list)
    chunks = split_documents(documents, chunk_size=300, chunk_overlap=50)

    # ---------- 2. 建向量库 ----------
    vectorstore = build_vectorstore(chunks)

    # ---------- 3. 可选：初始化 BGE-Reranker（首次运行会下载模型）----------
    use_rerank = True  # 改为 False 则只用向量检索，不用 rerank
    reranker = None
    if use_rerank:
        try:
            # 有 GPU 可改为 device="cuda:0", use_fp16=True
            reranker = get_reranker(device="cpu", use_fp16=False, model_name="BAAI/bge-reranker-base")
        except Exception as e:
            print(f"Reranker 加载失败，将不使用 rerank: {e}")
            use_rerank = False

    # ---------- 4. 可选：metadata 过滤（只从指定文件检索）----------
    # 不过滤则设为 None；只查 llm_knowledge.txt 则设为 {"file_name": "llm_knowledge.txt"}
    metadata_filter = None  # 或 {"file_name": "llm_knowledge.txt"}

    # ---------- 5. 批量问答 ----------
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
        answer = rag_pipeline(
            vectorstore,
            query,
            k=3,
            show_chunks=True,
            use_rerank=use_rerank,
            reranker=reranker,
            k_retrieve=10,
            metadata_filter=metadata_filter,
        )
        print(f"\n回答：{answer}")
