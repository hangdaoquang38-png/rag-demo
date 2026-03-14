# RAG Pipeline（含 Rerank + Metadata Filter）运行说明

## 一、环境与依赖

在 `LLM实习/0306rag_demo` 目录下，使用已有 conda 环境（如 `llm`）并安装：

```bash
# 激活环境
conda activate llm

# 安装 BGE-Reranker 所需库（若未装）
pip install FlagEmbedding

# 确保已有
pip install langchain-community langchain-text-splitters langchain-huggingface faiss-cpu requests
```

## 二、启动 Ollama（生成回答用）

在**另一个终端**启动 Ollama，并确保有 `llama3.2`：

```bash
ollama serve
ollama list   # 确认有 llama3.2
```

## 三、运行脚本

```bash
cd LLM实习/0306rag_demo
python rag_pipeline.py
```

首次开启 `use_rerank=True` 时会从 HuggingFace 下载 `BAAI/bge-reranker-base`（约几百 MB），需要网络。

## 四、代码里可调参数

| 位置 | 参数 | 说明 |
|------|------|------|
| `use_rerank = True` | 是否用 BGE rerank | 改为 `False` 则只做向量检索 |
| `get_reranker(..., model_name="BAAI/bge-reranker-base")` | 模型 | 可改为 `BAAI/bge-reranker-large`（更准更慢） |
| `device="cpu"` | 设备 | 有 GPU 改为 `"cuda:0"`，并设 `use_fp16=True` |
| `metadata_filter = None` | 检索过滤 | 只查某文件可设 `{"file_name": "llm_knowledge.txt"}` |
| `k_retrieve=10` | 召回数 | rerank 前先检索 10 条，再精排取 top 3 |
| `k=3` | 最终条数 | 拼进 prompt 的 chunk 数量 |

## 五、Metadata Filter 用法

- 不过滤：`metadata_filter = None`
- 只从 `llm_knowledge.txt` 检索：`metadata_filter = {"file_name": "llm_knowledge.txt"}`
- 只从 `test_doc.txt` 检索：`metadata_filter = {"file_name": "test_doc.txt"}`

`file_name` 在 `load_documents` 里已按文件名写入每个 chunk 的 metadata。

## 六、无 GPU 时

- 使用 `BAAI/bge-reranker-base`，`device="cpu"`，`use_fp16=False`
- 若仍太慢，可设 `use_rerank=False` 仅用向量检索

## 七、常见报错

1. **ModuleNotFoundError: No module named 'FlagEmbedding'**  
   → `pip install FlagEmbedding`

2. **Ollama 连接失败**  
   → 先运行 `ollama serve`，再跑脚本

3. **FAISS 的 filter 报错**  
   → 脚本里已做兼容：若 `similarity_search(..., filter=...)` 报错，会改为先多取再按 metadata 在内存里过滤
