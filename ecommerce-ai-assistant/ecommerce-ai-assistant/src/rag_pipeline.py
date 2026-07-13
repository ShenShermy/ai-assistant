"""
RAG 主链路 (Pipeline)
=====================

把三大优化点串成一条可跑通的链路:

    文档 → [切片策略] → 索引 → [混合检索 + Rerank] → [防幻觉 Prompt] → 回答

对应面试可讲的三个"调优动作":
  1. 切片:StructureAwareChunker 取代定长切片
  2. 检索:Hybrid(向量 + BM25 + RRF)+ Cross-Encoder Rerank
  3. 生成:强约束 Prompt,知识库无依据时必须拒答,并给出引用来源
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .chunking import Chunk, StructureAwareChunker
from .llm import BaseLLM, get_llm
from .retrieval import HybridRetriever, Retrieved


# 防幻觉系统提示:项目一的第三个优化点。
# 四条硬规则:只用资料 / 没依据必须拒答 / 标注来源 / 中文简洁。
ANTI_HALLUCINATION_SYSTEM = """你是跨境电商运营知识库助手。请严格遵守以下规则:

1. 只能依据【参考资料】中的内容回答,禁止使用资料之外的知识或自行推测。
2. 如果【参考资料】中没有能回答问题的信息,必须明确回复:
   "根据现有知识库,我无法回答这个问题。" —— 不要编造、不要脑补。
3. 回答末尾用 [来源N] 的形式标注你所依据的资料编号,便于核查。
4. 回答使用简体中文,专业、简洁、可执行。"""


@dataclass
class RAGAnswer:
    """一次问答的完整结果:问题 + 回答 + 支撑它的检索片段。"""
    question: str
    answer: str
    contexts: List[Retrieved]

    def cited_sources(self) -> List[str]:
        # 把召回片段格式化成"来源清单",便于在界面上展示引用
        return [f"[来源{i+1}] {r.chunk.text[:60]}..." for i, r in enumerate(self.contexts)]


class RAGPipeline:
    def __init__(
        self,
        chunk_size: int = 300,
        llm: Optional[BaseLLM] = None,   # 不传则由 get_llm() 自动选择
        embed_fn=None,                   # 生产环境传入真实 embedding
        rerank_fn=None,                  # 生产环境传入真实 Cross-Encoder
    ):
        # 组件在这里"装配":切片器 + LLM + 两个可插拔后端
        self.chunker = StructureAwareChunker(chunk_size=chunk_size)
        self.llm = llm or get_llm()
        self._embed_fn = embed_fn
        self._rerank_fn = rerank_fn
        self.retriever: Optional[HybridRetriever] = None  # 索引后才有
        self.chunks: List[Chunk] = []

    def index(self, text: str, source: str = "doc") -> "RAGPipeline":
        """建索引:切片 -> 构建检索器。返回 self 以支持链式调用。"""
        self.chunks = self.chunker.split(text, source=source)
        self.retriever = HybridRetriever(
            self.chunks, embed_fn=self._embed_fn, rerank_fn=self._rerank_fn
        )
        return self

    def _build_prompt(self, question: str, contexts: List[Retrieved]) -> str:
        """把召回片段拼成【参考资料】+【用户问题】的 user prompt。"""
        # 每个片段带上"来源N"和章节,方便模型按规则标注出处
        blocks = [
            f"[来源{i+1}]（章节:{r.chunk.section or '未知'}）\n{r.chunk.text}"
            for i, r in enumerate(contexts)
        ]
        refs = "\n\n".join(blocks) if blocks else "（无相关资料）"
        return f"【参考资料】\n{refs}\n\n【用户问题】\n{question}"

    def ask(self, question: str, top_k: int = 3, mode: str = "rerank") -> RAGAnswer:
        """完整问答:检索 -> 拼防幻觉 Prompt -> 调 LLM -> 返回带来源的结果。"""
        assert self.retriever is not None, "请先调用 .index() 建立索引"
        # 1) 检索(默认 rerank 模式)
        contexts = self.retriever.search(question, top_k=top_k, mode=mode)
        # 2) 组装 user prompt
        user_prompt = self._build_prompt(question, contexts)
        # 3) 用防幻觉 system prompt 调用模型
        answer = self.llm.chat(ANTI_HALLUCINATION_SYSTEM, user_prompt)
        return RAGAnswer(question=question, answer=answer, contexts=contexts)
