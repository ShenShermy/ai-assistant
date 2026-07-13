"""
检索质量评测 (Retrieval Evaluation)
===================================

对比四种检索模式在评测集上的命中率(Hit@k):
    vector  ->  bm25  ->  hybrid  ->  rerank
并单独统计"专有名词/编码类"问题(needle)的命中率 —— 这类问题最能证明
混合检索 + Rerank 相对纯向量的价值。

运行:
    python -m evaluation.evaluate
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# 把项目根目录加入 import 路径,保证脚本单独运行时能 import 到 src 包
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.chunking import StructureAwareChunker  # noqa: E402
from src.retrieval import HybridRetriever  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load_eval():
    """读取示例文档 + 评测问题集。"""
    doc = (ROOT / "data" / "sample_policy.md").read_text(encoding="utf-8")
    qs = json.loads((HERE / "test_questions.json").read_text(encoding="utf-8"))["questions"]
    return doc, qs


def hit(contexts, must_contain) -> bool:
    """
    Hit@k 命中判定:只要 top_k 召回片段里,有任意一个片段
    同时包含该题的全部 golden 关键词,就算命中。
    """
    for r in contexts:
        if all(kw in r.chunk.text for kw in must_contain):
            return True
    return False


def run(top_k: int = 3):
    # 1) 用结构感知切片建索引(chunk_size 调小到 220,让片段更聚焦)
    doc, questions = load_eval()
    chunks = StructureAwareChunker(chunk_size=220).split(doc, source="policy")
    retriever = HybridRetriever(chunks)

    # 2) 四种模式各跑一遍,分别累计"整体命中"和"专有名词类命中"
    modes = ["vector", "bm25", "hybrid", "rerank"]
    stats = {m: {"all_hit": 0, "needle_hit": 0} for m in modes}
    n_all = len(questions)
    n_needle = sum(1 for q in questions if q.get("needle"))  # 专有名词题总数

    for q in questions:
        for m in modes:
            ctx = retriever.search(q["q"], top_k=top_k, mode=m)
            if hit(ctx, q["must_contain"]):
                stats[m]["all_hit"] += 1
                if q.get("needle"):
                    stats[m]["needle_hit"] += 1

    # 3) 打印对比表
    print(f"\n索引:{len(chunks)} 个片段 | 评测:{n_all} 题(其中专有名词类 {n_needle} 题)")
    print(f"命中判定:Hit@{top_k}\n")
    print(f"{'检索模式':<12}{'整体命中率':<14}{'专有名词类命中率':<16}")
    print("-" * 44)
    label = {"vector": "纯向量", "bm25": "纯BM25", "hybrid": "混合检索", "rerank": "混合+Rerank"}
    for m in modes:
        a = stats[m]["all_hit"] / n_all                    # 整体命中率
        nd = stats[m]["needle_hit"] / max(n_needle, 1)     # 专有名词类命中率
        print(f"{label[m]:<12}{a:>6.0%}{'':<8}{nd:>6.0%}")
    print("-" * 44)

    # 4) 给一句"从 X 提升到 Y"的结论,方便直接抄进 README
    base = stats["vector"]["all_hit"] / n_all
    best = stats["rerank"]["all_hit"] / n_all
    print(f"\n结论:整体命中率从纯向量 {base:.0%} 提升到 混合+Rerank {best:.0%}"
          f"(+{(best - base) * 100:.0f}pp)。")
    return stats


if __name__ == "__main__":
    run()
