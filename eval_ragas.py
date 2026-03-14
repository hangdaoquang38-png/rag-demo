# -*- coding: utf-8 -*-
"""
基于 RAGAS 的 RAG 评估脚本。
流程：加载测试集 → 跑 RAG 收集 answer/contexts → 构建 RAGAS 数据集 → evaluate → 保存结果。
依赖：pip install ragas datasets langchain-community langchain-text-splitters langchain-huggingface faiss-cpu requests
Ollama 需已启动（rag 生成回答 + 可选作 RAGAS 裁判）。
"""
import os
import sys
import json

# 将当前目录加入路径，便于导入 rag_pipeline
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag_pipeline import (
    load_documents,
    split_documents,
    build_vectorstore,
    retrieve,
    generate_answer,
)


# ---------------------------------------------------------------------------
# 基于 llm_knowledge.txt + test_doc.txt 的测试集（问题 + 标准答案）
# 用于 RAG 输出收集 + RAGAS 的 answer_correctness / 人工对照
# ---------------------------------------------------------------------------
#构建query+ground_truth的测试集
EVAL_QUESTIONS_WITH_GROUND_TRUTH = [
    {
        "question": "什么是 Self-Attention？计算步骤是什么？",
        "ground_truth": "Self-Attention 是 Transformer 的核心机制，能同时看到序列中所有位置的信息。计算步骤：输入 X 经三个投影矩阵得到 Q、K、V；计算注意力分数 Score = Q×K^T/sqrt(d_k)；对分数做 Softmax 得权重；用权重加权 V 得到输出。",
    },
    {

        "question": "GQA 和 MHA 有什么区别？",
        "ground_truth": "MHA 每个 Head 有独立的 Q、K、V。GQA 是 MHA 的优化版本，将 Head 分成几组，每组共享 K、V，在节省 KV Cache 和效果之间折中。MQA 则是所有 Head 共享一组 K、V。",
    },
    {
        "question": "RAG 的流程是什么？",
        "ground_truth": "RAG 是检索增强生成。流程：文档加载 → 切分 chunk → 向量化 → 存入向量数据库 → 用户提问时检索相关 chunk → 拼入 prompt → LLM 生成回答。好处是减少幻觉、支持外部知识、知识可更新。",
    },
    {
        "question": "LoRA 的核心思想是什么？",
        "ground_truth": "LoRA 是参数高效微调方法。核心思想：在原始权重矩阵旁边加一个低秩矩阵（A×B），只训练这个小矩阵，冻结原始参数。训练参数少、效果接近全量微调。",
    },
    {
        "question": "DeepSeek-V3 用了什么架构？",
        "ground_truth": "DeepSeek-V3 采用 MoE（混合专家）架构，总参数量 671B，每次推理只激活 37B 参数。使用 256 个专家，每次激活 Top-8；还引入 MLA（Multi-head Latent Attention）替代标准 MHA 以减少 KV Cache。",
    },
    {
        "question": "RoPE 是什么？解决什么问题？",
        "ground_truth": "RoPE 是旋转位置编码，通过旋转向量来编码位置信息，支持外推到更长序列。",
    },
    {
        "question": "MHA 和 Multi-Head Attention 是什么？",
        "ground_truth": "MHA（Multi-Head Attention）将 Q、K、V 拆成多个 Head，每个 Head 独立算注意力，最后拼接。不同 Head 可以关注不同的信息模式。",
    },
    {
        "question": "LLaMA 用了哪些技术？",
        "ground_truth": "LLaMA 使用 RMSNorm、SwiGLU、RoPE 等技术；LLaMA2-70B 采用 GQA 来减少 KV Cache。",
    },
    {
        "question": "MoE 是什么？",
        "ground_truth": "MoE（Mixture of Experts）把 FFN 层拆成多个专家，每个 token 经路由器选出 Top-K 个专家处理。总参数量大但每次只激活一部分，计算量小。DeepSeek-V3 使用 MoE 架构。",
    },
    {
        "question": "Qwen 和 LLaMA 各有什么特点？",
        "ground_truth": "Qwen 是阿里的大模型系列，擅长中文、支持多语言，使用 GQA 和 RoPE。LLaMA 是 Meta 的开源系列，有 7B/13B/70B 等版本，使用 RMSNorm、SwiGLU、RoPE、GQA 等。",
    },
]


def run_rag_and_collect(vectorstore, questions_with_gt, k=3, use_rerank=False, reranker=None, metadata_filter=None):
    """对每个问题跑 RAG，收集 question, contexts, answer；ground_truth 从测试集带出。"""
    questions = []
    contexts_list = []
    answers = []
    ground_truths = []

    for item in questions_with_gt:
        q = item["question"]
        gt = item.get("ground_truth", "")

        # 检索
        if metadata_filter is not None:
            docs = retrieve(vectorstore, q, k=k, metadata_filter=metadata_filter)
        else:
            docs = retrieve(vectorstore, q, k=k)

        if use_rerank and reranker is not None:
            from rag_pipeline import rerank_with_bge
            docs = rerank_with_bge(q, docs, reranker, top_k=k, normalize=True)

        contexts = [doc.page_content for doc in docs]
        context_str = "\n\n".join(contexts)
        answer = generate_answer(q, context_str)

        questions.append(q)
        contexts_list.append(contexts)
        answers.append(answer)
        ground_truths.append(gt)
        print(f"  [已收集] {q[:40]}...")

    return questions, contexts_list, answers, ground_truths


def run_ragas_evaluate(questions, contexts_list, answers, ground_truths, use_ollama_as_judge=True):
    """
    调用 RAGAS 做评估。
    RAGAS 内部会用 LLM 做 Faithfulness 等指标；默认用 OpenAI，若 use_ollama_as_judge=True 则用本地 Ollama。
    """
    try:
        from datasets import Dataset
    except ImportError:
        raise ImportError("请安装: pip install datasets")

    try:
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy, answer_correctness
    except ImportError:
        raise ImportError("请安装: pip install ragas")

    # RAGAS 需要的数据格式：每行 question, contexts（列表的列表）, answer, ground_truth
    eval_dict = {
        "question": questions,
        "contexts": contexts_list,
        "answer": answers,
        "ground_truth": ground_truths,
    }
    dataset = Dataset.from_dict(eval_dict)

    # 可选：用 Ollama 作为 RAGAS 的裁判 LLM（需 Ollama 已启动且兼容）
    llm_for_ragas = None
    if use_ollama_as_judge:
        try:
             

    metrics = [faithfulness, answer_relevancy]
    # ground_truth 非空时可加 answer_correctness
    if any(gt.strip() for gt in ground_truths):
        metrics.append(answer_correctness)

    print("\n正在运行 RAGAS 评估（Faithfulness / Answer Relevancy / Answer Correctness）...")
    if llm_for_ragas is not None:
        result = evaluate(dataset, metrics=metrics, llm=llm_for_ragas)
    else:
        result = evaluate(dataset, metrics=metrics)

    return result, dataset


def main():
    import argparse
    parser = argparse.ArgumentParser(description="RAGAS 评估：基于现有 txt 知识库跑 RAG 并打分")
    parser.add_argument("--no-rerank", action="store_true", help="不使用 BGE rerank")
    parser.add_argument("--filter-file", type=str, default=None, help="只从该文件检索，如 llm_knowledge.txt")
    parser.add_argument("--use-ollama-judge", action="store_true", help="用 Ollama 作为 RAGAS 裁判 LLM")
    parser.add_argument("--out", type=str, default="eval_ragas_result.json", help="结果保存路径")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(base_dir)
    file_list = ["test_doc.txt", "llm_knowledge.txt"]
    for f in file_list:
        if not os.path.isfile(f):
            print(f"缺少文件: {f}，请将脚本放在 0306rag_demo 目录下并确保存在 test_doc.txt 与 llm_knowledge.txt")
            return

    print("1. 加载文档并构建向量库...")
    documents = load_documents(file_list)
    chunks = split_documents(documents, chunk_size=300, chunk_overlap=50)
    vectorstore = build_vectorstore(chunks)

    reranker = None
    use_rerank = not args.no_rerank
    if use_rerank:
        try:
            from rag_pipeline import get_reranker
            reranker = get_reranker(device="cpu", use_fp16=False, model_name="BAAI/bge-reranker-base")
        except Exception as e:
            print(f"Reranker 未加载，将不使用 rerank: {e}")
            use_rerank = False

    metadata_filter = None
    if args.filter_file:
        metadata_filter = {"file_name": args.filter_file}

    print("\n2. 对每个测试问题跑 RAG，收集 answer 与 contexts...")
    questions, contexts_list, answers, ground_truths = run_rag_and_collect(
        vectorstore,
        EVAL_QUESTIONS_WITH_GROUND_TRUTH,
        k=3,
        use_rerank=use_rerank,
        reranker=reranker,
        metadata_filter=metadata_filter,
    )

    print("\n3. 运行 RAGAS 评估...")
    try:
        result, dataset = run_ragas_evaluate(
            questions, contexts_list, answers, ground_truths,
            use_ollama_as_judge=args.use_ollama_judge,
        )
    except Exception as e:
        print(f"RAGAS 评估失败（若未配置 OPENAI_API_KEY，可尝试 --use-ollama-judge）: {e}")
        # 仍保存原始 RAG 输出供人工查看
        out_data = {
            "questions": questions,
            "answers": answers,
            "contexts": [[c[:200] for c in ctx] for ctx in contexts_list],
            "ground_truths": ground_truths,
            "ragas_error": str(e),
        }
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out_data, f, ensure_ascii=False, indent=2)
        print(f"已保存 RAG 输出与错误信息到 {args.out}")
        return

    # 4. 保存结果
    out_data = {
        "scores": result if hasattr(result, "__dict__") else str(result),
        "questions": questions,
        "answers": answers,
        "ground_truths": ground_truths,
    }
    try:
        if hasattr(result, "to_pandas"):
            df = result.to_pandas()
            out_data["scores_df"] = df.to_dict(orient="records")
        if hasattr(result, "scores"):
            out_data["scores"] = result.scores
    except Exception:
        out_data["scores"] = str(result)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_data, f, ensure_ascii=False, indent=2)
    print(f"\n4. 结果已保存到 {args.out}")
    print("RAGAS 评估完成。")
    if hasattr(result, "scores"):
        print("得分摘要:", result.scores)


if __name__ == "__main__":
    main()
