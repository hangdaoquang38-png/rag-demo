# api_rag.py：用 FastAPI 把 RAG 封装成完整的 API 服务
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional

from rag_pipeline import (
    load_documents,
    split_documents,
    build_vectorstore,
    retrieve,
    generate_answer,
)

app = FastAPI(
    title="RAG 知识库问答 API",
    description="基于 FAISS + Ollama 的 RAG 问答服务",
    version="1.0.0",
)


# ==================== 向量库管理 ====================

VECTORSTORE = None

def get_vectorstore():
    """
    获取 FAISS 向量库（依赖注入用）。
    第一次调用时加载文档并建库，之后复用缓存。
    """
    global VECTORSTORE
    if VECTORSTORE is None:
        file_list = ["test_doc.txt", "llm_knowledge.txt"]
        for f in file_list:
            if not os.path.isfile(f):
                raise HTTPException(status_code=500, detail=f"缺少知识库文件: {f}")
        documents = load_documents(file_list)
        chunks = split_documents(documents, chunk_size=300, chunk_overlap=50)
        VECTORSTORE = build_vectorstore(chunks)
    return VECTORSTORE


# ==================== Pydantic 请求 / 响应模型 ====================

class QueryRequest(BaseModel):
    question: str = Field(..., description="用户问题", example="什么是 RAG？")
    top_k: int = Field(default=3, ge=1, le=20, description="检索 chunk 数量")

class QueryResponse(BaseModel):
    answer: str = Field(..., description="LLM 生成的回答")
    contexts: List[str] = Field(default=[], description="检索到的 chunk 摘要列表")

class HealthResponse(BaseModel):
    status: str
    message: str


# ==================== 路由 ====================

# ---------- GET /：健康检查 ----------
@app.get("/", response_model=HealthResponse)
def root():
    return HealthResponse(status="ok", message="RAG API 已就绪")


# ---------- GET /docs/{doc_name}：查看知识库文件（路径参数示例）----------
@app.get("/docs/{doc_name}")
def get_doc_info(doc_name: str):
    filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), doc_name)
    if os.path.isfile(filepath):
        size_kb = os.path.getsize(filepath) / 1024
        return {"file": doc_name, "exists": True, "size_kb": round(size_kb, 2)}
    else:
        raise HTTPException(status_code=404, detail=f"文件 {doc_name} 不存在")


# ---------- POST /query：同步版 RAG 问答（使用依赖注入）----------
@app.post("/query", response_model=QueryResponse)
def query_rag(req: QueryRequest, vs=Depends(get_vectorstore)):
    try:
        docs = retrieve(vs, req.question, k=req.top_k, metadata_filter=None)
        context_str = "\n\n".join([d.page_content for d in docs])
        answer = generate_answer(req.question, context_str)
        contexts = [d.page_content[:200] + "..." for d in docs]
        return QueryResponse(answer=answer, contexts=contexts)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG 处理失败: {str(e)}")


# ---------- POST /query/async：异步版 RAG 问答（演示 async def）----------
@app.post("/query/async", response_model=QueryResponse)
async def query_rag_async(req: QueryRequest, vs=Depends(get_vectorstore)):
    try:
        docs = retrieve(vs, req.question, k=req.top_k, metadata_filter=None)
        context_str = "\n\n".join([d.page_content for d in docs])
        answer = generate_answer(req.question, context_str)
        contexts = [d.page_content[:200] + "..." for d in docs]
        return QueryResponse(answer=answer, contexts=contexts)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG 处理失败: {str(e)}")
