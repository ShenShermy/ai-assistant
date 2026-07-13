"""
演示二:RAG 端到端(混合检索 + Rerank + 防幻觉)
    python examples/demo_rag.py
无 API key 时以 EchoLLM 展示最终拼装的 Prompt;配置 DEEPSEEK_API_KEY 后为真实回答。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag_pipeline import RAGPipeline

ROOT = Path(__file__).resolve().parents[1]
doc = (ROOT / "data" / "sample_policy.md").read_text(encoding="utf-8")

rag = RAGPipeline(chunk_size=220).index(doc, source="policy")

print("=" * 60)
print("RAG 端到端演示")
print("=" * 60)

# 1) 专有名词类问题:混合检索的强项
q1 = "无线蓝牙耳机出口美国的 HTS 编码是多少?"
ans = rag.ask(q1, top_k=3, mode="rerank")
print(f"\nQ: {q1}")
print("召回片段(rerank 后 top-3):")
for i, r in enumerate(ans.contexts):
    print(f"  [{i+1}] score={r.score:.3f} 章节={r.chunk.section} :: {r.chunk.text[:50]}…")
print(f"\nA:\n{ans.answer[:400]}")

# 2) 防幻觉:知识库里没有的问题,应触发拒答
q2 = "你们支持货到付款吗?"
ans2 = rag.ask(q2, top_k=3, mode="rerank")
print("\n" + "-" * 60)
print(f"\nQ(防幻觉测试,知识库无此信息): {q2}")
print(f"A:\n{ans2.answer[:400]}")
