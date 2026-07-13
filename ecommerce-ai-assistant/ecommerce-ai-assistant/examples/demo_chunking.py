"""
演示一:切片策略对比(可离线运行,无需 API key)
    python examples/demo_chunking.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.chunking import FixedSizeChunker, StructureAwareChunker, compare_chunkers

ROOT = Path(__file__).resolve().parents[1]
doc = (ROOT / "data" / "sample_policy.md").read_text(encoding="utf-8")

print("=" * 60)
print("切片策略对比:定长切片 (baseline) vs 结构感知切片 (优化)")
print("=" * 60)

metrics = compare_chunkers(doc, chunk_size=220)
print("\n[量化指标]")
print(f"  定长切片      : {metrics['fixed']}")
print(f"  结构感知切片  : n_chunks={metrics['structure_aware']['n_chunks']}, "
      f"avg_len={metrics['structure_aware']['avg_len']}, "
      f"broken_ratio={metrics['structure_aware']['broken_ratio']}")
print(f"  识别到的章节  : {metrics['structure_aware']['sections']}")

print("\n[定长切片:前 2 个片段] —— 注意句子/表格被硬切")
for c in FixedSizeChunker(220).split(doc)[:2]:
    print(f"  ▸ {c.text[:90]}…")

print("\n[结构感知切片:前 2 个片段] —— 带章节上下文,语义完整")
for c in StructureAwareChunker(220).split(doc)[:2]:
    print(f"  ▸ (章节:{c.section}) {c.text[:90]}…")
