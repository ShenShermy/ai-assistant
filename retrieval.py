"""
混合检索与重排序 (Hybrid Retrieval + Rerank)
=============================================

项目一"展示调优过程"的第二个可量化优化点。

问题:纯向量检索对**专有名词 / 型号 / SKU / 关税编码**这类关键词很弱
(语义相近但字面不同,反而把正确片段挤下去)。跨境电商文档里全是
"HTS Code 6109.10"、"SKU-A203"、"FBA 仓储费" 这种词,纯向量必翻车。

解决方案(两级):
  1. 混合检索 (Hybrid) = 向量语义检索  +  BM25 关键词检索,用 RRF 融合;
  2. 重排序 (Rerank)   = 用 Cross-Encoder 对候选集做二次精排,取 Top-K。

向量后端与 Rerank 后端都做成可插拔接口:
  - 线上推荐: BGE-M3 embedding + bge-reranker-v2-m3(或 Cohere Rerank);
  - 离线/无 GPU: 内置一个轻量 fallback,保证 pipeline 可跑通、可演示。
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

from rank_bm25 import BM25Okapi

from .chunking import Chunk


def _stable_hash(s: str) -> int:
    """
    确定性哈希。
    为什么不用内置 hash():它受 PYTHONHASHSEED 影响,每次进程结果不同,
    会导致 fallback 向量、评测命中率无法复现。用 md5 取前 8 字节保证稳定。
    """
    return int.from_bytes(hashlib.md5(s.encode("utf-8")).digest()[:8], "big")


# --------------------------------------------------------------------------- #
# 分词:中英文混排的简单分词,够 BM25 用。线上可换 jieba / 专业分词器。
# 正则含义:连续的英文字母或数字 视为一个 token;每个汉字 各自为一个 token。
# --------------------------------------------------------------------------- #
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> List[str]:
    # 统一小写后按上面的正则抽 token
    return _TOKEN_RE.findall(text.lower())


@dataclass
class Retrieved:
    """一条检索结果 = 片段 + 分数 + 来自哪条通道(便于调试和展示)。"""
    chunk: Chunk
    score: float
    channel: str = ""   # "vector" / "bm25" / "hybrid" / "rerank"


# --------------------------------------------------------------------------- #
# 向量后端(可插拔)。传入一个 embed 函数即用真实 embedding;不传则用 fallback。
# EmbedFn: 输入一批文本,输出一批等长向量。
# --------------------------------------------------------------------------- #
EmbedFn = Callable[[Sequence[str]], List[List[float]]]


def _char_ngrams(text: str, n: int = 3) -> List[str]:
    """把文本切成字符三元组(先去掉所有空白)。例如 "abcd" -> ["abc","bcd"]。"""
    t = re.sub(r"\s+", "", text.lower())
    # 长度不足 n 时,退化为整串本身,避免返回空列表
    return [t[i : i + n] for i in range(max(len(t) - n + 1, 0))] or [t]


def _hashing_embed(texts: Sequence[str], dim: int = 512) -> List[List[float]]:
    """
    离线 fallback embedding:基于**字符三元组**的稠密近似 + 归一化。

    为什么用字符 n-gram 而不是词哈希?—— 这样它更像真实稠密向量:
    擅长捕捉整体语义/字面相近,但对 "8518.30.20"、"TSHIRT-BLK-L-A203"
    这类**低频专有名词/编码**不敏感(单个 token 的信号被大量 n-gram 稀释),
    从而真实复现"纯向量检索在专有名词上翻车"的现象。
    生产环境请传入真实 embed 函数(BGE-M3 / OpenAI / DeepSeek)。
    """
    vecs = []
    for t in texts:
        v = [0.0] * dim                       # 定长向量,初始全 0
        for g in _char_ngrams(t):
            # 用稳定哈希把每个三元组映射到某一维,做词袋计数(hashing trick)
            v[_stable_hash(g) % dim] += 1.0
        # L2 归一化,使后面的点积等价于余弦相似度
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        vecs.append([x / norm for x in v])
    return vecs


def _cosine(a: List[float], b: List[float]) -> float:
    # 两个已归一化向量的点积 == 余弦相似度
    return sum(x * y for x, y in zip(a, b))


# --------------------------------------------------------------------------- #
# 检索器:一次建索引,支持 vector / bm25 / hybrid / rerank 四种模式
# --------------------------------------------------------------------------- #
class HybridRetriever:
    def __init__(
        self,
        chunks: List[Chunk],
        embed_fn: Optional[EmbedFn] = None,      # 不传则用离线 fallback
        rerank_fn: Optional[Callable[[str, List[str]], List[float]]] = None,
    ):
        self.chunks = chunks
        self.embed_fn = embed_fn or _hashing_embed
        self.rerank_fn = rerank_fn
        # 预处理:分词后喂给 BM25 建立关键词索引
        self._corpus_tokens = [tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(self._corpus_tokens)
        # 预计算所有片段的向量(建索引阶段做一次,查询时只算 query 向量)
        self._doc_vecs = self.embed_fn([c.text for c in chunks])

    # ---- 单通道:向量语义检索 ----
    def _vector_search(self, query: str, k: int) -> List[Retrieved]:
        qv = self.embed_fn([query])[0]                    # query 向量
        # 逐片段算余弦相似度
        scored = [
            Retrieved(c, _cosine(qv, dv), "vector")
            for c, dv in zip(self.chunks, self._doc_vecs)
        ]
        scored.sort(key=lambda r: r.score, reverse=True)  # 高分在前
        return scored[:k]

    # ---- 单通道:BM25 关键词检索 ----
    def _bm25_search(self, query: str, k: int) -> List[Retrieved]:
        # BM25 对每个片段给出一个关键词匹配分(对专有名词/编码特别敏感)
        scores = self._bm25.get_scores(tokenize(query))
        scored = [Retrieved(c, float(s), "bm25") for c, s in zip(self.chunks, scores)]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:k]

    # ---- RRF 融合:排名倒数加权,天然免去两路分数量纲不一致的问题 ----
    @staticmethod
    def _rrf(rank_lists: List[List[Retrieved]], k_rrf: int = 60) -> List[Retrieved]:
        """
        Reciprocal Rank Fusion:只看片段在各通道里的"排名",不看原始分数,
        因此不用担心向量分(0~1)和 BM25 分(0~几十)量纲不同。
        某片段的融合分 = Σ 1/(k_rrf + 排名)。k_rrf=60 是业界常用经验值。
        """
        agg: dict[int, float] = {}      # 片段 index -> 累计融合分
        holder: dict[int, Chunk] = {}   # 片段 index -> 片段对象(去重用)
        for ranked in rank_lists:                 # 遍历每条通道的排名列表
            for rank, r in enumerate(ranked):     # rank 从 0 开始
                cid = r.chunk.index
                agg[cid] = agg.get(cid, 0.0) + 1.0 / (k_rrf + rank + 1)
                holder[cid] = r.chunk
        fused = [Retrieved(holder[cid], score, "hybrid") for cid, score in agg.items()]
        fused.sort(key=lambda r: r.score, reverse=True)
        return fused

    # ---- 对外主接口:按 mode 选择检索策略 ----
    def search(
        self,
        query: str,
        top_k: int = 3,          # 最终返回条数
        candidate_k: int = 8,    # 混合/重排前的候选集大小(召回宽一点,精排再收窄)
        mode: str = "rerank",    # "vector" | "bm25" | "hybrid" | "rerank"
    ) -> List[Retrieved]:
        # 单通道模式:直接返回
        if mode == "vector":
            return self._vector_search(query, top_k)
        if mode == "bm25":
            return self._bm25_search(query, top_k)

        # hybrid / rerank 共同的第一步:两路各取 candidate_k,再 RRF 融合
        vec = self._vector_search(query, candidate_k)
        bm = self._bm25_search(query, candidate_k)
        fused = self._rrf([vec, bm])[:candidate_k]

        if mode == "hybrid":
            return fused[:top_k]

        # rerank 模式:对融合后的候选集再做一次精排,取 top_k
        return self._rerank(query, fused)[:top_k]

    # ---- 重排序:对候选集二次精排 ----
    def _rerank(self, query: str, candidates: List[Retrieved]) -> List[Retrieved]:
        if not candidates:
            return []
        docs = [r.chunk.text for r in candidates]
        # 有真实 Cross-Encoder 就用它;否则退到离线 fallback 打分
        if self.rerank_fn is not None:
            scores = self.rerank_fn(query, docs)          # 线上:Cross-Encoder
        else:
            scores = _fallback_rerank(query, docs)        # 离线:词重叠打分
        reranked = [
            Retrieved(r.chunk, float(s), "rerank")
            for r, s in zip(candidates, scores)
        ]
        reranked.sort(key=lambda r: r.score, reverse=True)
        return reranked


def _fallback_rerank(query: str, docs: List[str]) -> List[float]:
    """
    离线重排 fallback:用"查询词在片段中的覆盖度 / sqrt(片段长度)"打分。
    除以 sqrt(长度) 是为了抑制长片段仅因为字多而虚高。
    真实项目请替换为 Cross-Encoder(如 bge-reranker-v2-m3)。
    """
    q = set(tokenize(query))       # 查询词集合
    out = []
    for d in docs:
        toks = tokenize(d)
        if not toks:
            out.append(0.0)
            continue
        overlap = sum(1 for t in toks if t in q)     # 命中的查询词个数(含重复)
        out.append(overlap / math.sqrt(len(toks)))
    return out
