"""
切片策略 (Chunking Strategy)
============================

RAG 效果的第一道关卡。默认的"定长切片"会在句子/表格/代码中间硬切,
把一条完整的商品政策或参数拆散,导致检索命中的片段语义不完整,
进而放大 AI 幻觉。

本模块提供两种策略并支持直接对比:
  - FixedSizeChunker        : 定长切片(基线 / baseline)
  - StructureAwareChunker   : 结构感知切片(按标题 / 段落递归切分,优化版)

这是项目一"展示调优过程"的第一个可量化优化点。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List


# ========================================================================== #
# 数据结构:一个切片单元
# ========================================================================== #
@dataclass
class Chunk:
    """
    一个切片单元。RAG 里检索和喂给大模型的最小粒度都是它。
    字段说明:
      text    : 片段正文
      index   : 片段在全文中的序号(检索融合 RRF 时用它做唯一标识)
      source  : 来源文档名,方便回答时标注出处
      section : 所属标题(仅结构感知切片会填充,用于保留"这段在讲什么")
      meta    : 预留扩展字段(页码、URL 等)
    """
    text: str
    index: int
    source: str = ""
    section: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def n_chars(self) -> int:
        # 片段字符数,统计平均长度 / 长度稳定性时用
        return len(self.text)


# ========================================================================== #
# 策略一:定长切片(基线)
# ========================================================================== #
class FixedSizeChunker:
    """
    定长切片(基线策略)。

    按固定字符数滑动窗口切分,不理会文档结构。实现简单,但极易切碎
    表格、参数列表和句子 —— 这正是我们后面要用结构感知切片去改进的问题。
    """

    def __init__(self, chunk_size: int = 300, overlap: int = 30):
        # chunk_size: 每片目标长度;overlap: 相邻片重叠字符数(缓解边界信息丢失)
        assert 0 <= overlap < chunk_size, "overlap 必须小于 chunk_size"
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, text: str, source: str = "") -> List[Chunk]:
        text = text.strip()
        chunks: List[Chunk] = []
        # start: 当前窗口起点;idx: 片段序号
        start, idx = 0, 0
        # 每次前进 (chunk_size - overlap),留出重叠区
        step = self.chunk_size - self.overlap
        while start < len(text):
            # 直接按字符位置硬切 —— 注意这里不看标点/结构,是"翻车"的根源
            piece = text[start : start + self.chunk_size]
            chunks.append(Chunk(text=piece.strip(), index=idx, source=source))
            start += step
            idx += 1
        return chunks


# ========================================================================== #
# 策略二:结构感知递归切片(优化)
# ========================================================================== #
class StructureAwareChunker:
    """
    结构感知递归切片(优化策略)。

    思路对标 LangChain 的 RecursiveCharacterTextSplitter,但针对
    Markdown / 商品政策文档做了增强:

      1. 先按 Markdown 标题 (#, ##, ###) 把文档切成语义段落,保留标题上下文;
      2. 段落过长时,按分隔符优先级递归下切:
         段落分隔 > 换行 > 句号/分号 > 逗号 > 字符;
      3. 尽量不在句子中间断开,保证每个片段语义自洽。

    结果:检索命中的片段更完整,少了"半句话"和"被腰斩的表格",
    显著降低下游生成的幻觉率。
    """

    # 递归分隔符,优先级从高到低:先尝试在段落/换行处切,实在太长再退到句号、逗号、单字符
    SEPARATORS = ["\n\n", "\n", "。", "；", ";", ".", "，", ",", " ", ""]
    # 匹配 Markdown 标题行:1~6 个 # + 标题文字
    HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)

    def __init__(self, chunk_size: int = 300, overlap: int = 30):
        self.chunk_size = chunk_size
        self.overlap = overlap

    # ---- 第一层:按标题切段 ----
    def _split_by_heading(self, text: str):
        """把全文按标题切成 (标题, 该标题下的正文) 的若干段。"""
        matches = list(self.HEADING_RE.finditer(text))
        # 文档里一个标题都没有:整篇当作一段,标题为空
        if not matches:
            yield "", text
            return
        # 有标题:每个标题的正文 = 本标题结尾 到 下一个标题开头 之间的内容
        for i, m in enumerate(matches):
            heading = m.group(2).strip()                 # 标题文字
            body_start = m.end()                          # 正文起点(标题行之后)
            # 正文终点 = 下一个标题的起点;若已是最后一个标题,则到文末
            body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            yield heading, text[body_start:body_end].strip()

    # ---- 第二层:段落过长时递归下切 ----
    def _recursive_split(self, text: str, seps: List[str]) -> List[str]:
        """
        对一段文本按分隔符优先级递归切分,尽量凑满 chunk_size 又不切断句子。
        终止条件:文本已足够短,或分隔符用完。
        """
        if len(text) <= self.chunk_size or not seps:
            return [text] if text.strip() else []

        # 取当前优先级最高的分隔符 sep,剩下的留给下一层递归
        sep, *rest = seps
        # sep 为空串时表示"退到逐字符切"
        parts = text.split(sep) if sep else list(text)

        chunks, buf = [], ""      # buf: 正在累积、还没凑满 chunk_size 的缓冲区
        for part in parts:
            # 试着把 part 追加进缓冲区(补回被 split 掉的分隔符)
            candidate = buf + (sep if buf else "") + part
            if len(candidate) <= self.chunk_size:
                # 没超长,继续累积
                buf = candidate
            else:
                # 超长了:先把已累积的 buf 落一片
                if buf:
                    chunks.append(buf)
                # 如果单个 part 本身就超长,用更细的分隔符继续递归切它
                if len(part) > self.chunk_size:
                    chunks.extend(self._recursive_split(part, rest))
                    buf = ""
                else:
                    buf = part
        # 循环结束,把最后残留的缓冲区落片
        if buf.strip():
            chunks.append(buf)
        return [c for c in chunks if c.strip()]

    def split(self, text: str, source: str = "") -> List[Chunk]:
        chunks: List[Chunk] = []
        idx = 0
        # 先按标题分段,再对每段递归下切
        for heading, body in self._split_by_heading(text):
            if not body:
                continue
            for piece in self._recursive_split(body, self.SEPARATORS):
                # 关键动作:把标题作为上下文拼回片段,检索时不丢失"这段在讲什么"
                prefixed = f"【{heading}】{piece}" if heading else piece
                chunks.append(
                    Chunk(text=prefixed.strip(), index=idx, source=source, section=heading)
                )
                idx += 1
        return chunks


# ========================================================================== #
# 对比工具:产出可写进 README 的量化指标
# ========================================================================== #
def compare_chunkers(text: str, chunk_size: int = 300) -> dict:
    """
    对比两种切片策略,产出可量化指标:
      - 片段数量
      - 平均片段长度
      - "被腰斩"片段占比:结尾不是完整标点、疑似句子被切断(越低越好)
    """
    fixed = FixedSizeChunker(chunk_size).split(text)
    struct = StructureAwareChunker(chunk_size).split(text)

    def broken_ratio(chunks: List[Chunk]) -> float:
        # 判据:片段最后一个字符不是句末标点 => 视为被切断
        if not chunks:
            return 0.0
        enders = "。！？；.!?;】" + "\n"
        broken = sum(1 for c in chunks if c.text and c.text[-1] not in enders)
        return round(broken / len(chunks), 3)

    def avg_len(chunks):
        return round(sum(c.n_chars for c in chunks) / max(len(chunks), 1), 1)

    return {
        "fixed": {
            "n_chunks": len(fixed),
            "avg_len": avg_len(fixed),
            "broken_ratio": broken_ratio(fixed),
        },
        "structure_aware": {
            "n_chunks": len(struct),
            "avg_len": avg_len(struct),
            "broken_ratio": broken_ratio(struct),
            # 顺带把识别出的章节列出来,证明"结构感知"确实生效
            "sections": sorted({c.section for c in struct if c.section}),
        },
    }
