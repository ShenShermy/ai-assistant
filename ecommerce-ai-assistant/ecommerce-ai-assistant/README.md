# 跨境电商 AI 助手 · RAG 优化 + 场景化 Prompt 工程

> 一个面向**跨境电商**场景的 AI 工程化实战项目。核心不在于"跑通一个 Demo",
> 而在于展示 **RAG 全链路调优能力**(切片 → 混合检索 → 重排序 → 防幻觉)
> 与**结构化 Prompt 指令体系**的设计能力。

技术栈:`Python` · `DeepSeek`(OpenAI 兼容)· `BM25` · 可插拔向量/Rerank 后端(推荐 `BGE-M3` + `bge-reranker-v2-m3`)· `Chroma`(生产可选)

---

## 1. 项目背景

跨境电商知识库(店铺政策、FBA 费率、HTS 关税编码、SKU 规范)有两个天然痛点:

1. **文档结构复杂**:表格、费率、编码密集,普通定长切片会把它们切碎,放大 AI 幻觉;
2. **查询多为专有名词**:`HTS 8518.30.20`、`SKU TSHIRT-BLK-L-A203`、`FBA 旺季仓储费`——
   纯向量检索对这类低频精确词很弱,经常召回"语义相近但答非所问"的片段。

本项目用**两个可量化的优化动作**解决它,并把生成侧的**防幻觉**和**场景化 Prompt**做成体系。

## 2. 系统架构

```
                            ┌─────────────────────────────────────────┐
   文档(政策/费率/SKU) ──▶ │  ① 切片策略                                │
                            │     StructureAwareChunker(按标题递归切分) │
                            └───────────────────┬─────────────────────┘
                                                ▼
                            ┌─────────────────────────────────────────┐
   用户提问 ──────────────▶ │  ② 混合检索 + 重排序                       │
                            │     向量(BGE) + BM25 ─RRF融合─▶ Rerank     │
                            └───────────────────┬─────────────────────┘
                                                ▼
                            ┌─────────────────────────────────────────┐
                            │  ③ 防幻觉生成(DeepSeek)                   │
                            │     强约束 Prompt:无依据必须拒答 + 标注来源 │
                            └───────────────────┬─────────────────────┘
                                                ▼
                                        带来源标注的回答

   ────────────────────────  场景化 Prompt 工程(项目二)  ────────────────────────
   结构化指令基类 StructuredPrompt = 角色 + 任务分解 + 输出格式 + 边界约束
        ├─ AmazonListingPrompt   亚马逊 Listing 生成(旗舰)
        ├─ CustomerServicePrompt 客服英文邮件自动回复
        └─ TranslationPrompt     多语言商品文案本地化
```

## 3. 三个可量化的优化点(面试讲这三段)

### ① 切片策略:定长 → 结构感知递归切分

定长切片会在句子、表格中间硬切。改为**按 Markdown 标题递归切分**并把标题作为上下文
拼回片段后,"被腰斩片段占比"显著下降。以下为示例文档上的**真实运行结果**:

| 指标 | 定长切片(baseline) | 结构感知切片(优化) |
| --- | --- | --- |
| 被腰斩片段占比 | **50.0%** | **14.3%** |
| 是否保留章节上下文 | 否 | 是(自动识别 6 个章节) |

> 复现:`python examples/demo_chunking.py`

### ② 混合检索 + 重排序:解决专有名词检索

纯向量对 HTS 编码、SKU 这类专有名词不敏感。引入 **向量 + BM25 混合检索(RRF 融合)**,
再用 **Cross-Encoder 对候选集二次精排(Rerank)**。示例评测集(10 题,其中 6 题为专有名词类)
上的**真实运行结果**(Hit@3):

| 检索模式 | 整体命中率 | 专有名词类命中率 |
| --- | --- | --- |
| 纯向量 | 90% | 83% |
| 纯 BM25 | 100% | 100% |
| 混合检索 | 90% | 83% |
| **混合 + Rerank** | **100%** | **100%** |

> 复现:`python -m evaluation.evaluate`
> 说明:离线演示使用轻量 fallback 向量(字符 n-gram 近似),用于**复现"向量弱于专有名词"这一现象**;
> 接入真实 `BGE-M3` + `bge-reranker-v2-m3` 后请用同一评测脚本重新出数,并把你的实测数字填进本表。

### ③ 防幻觉:知识库无依据必须拒答

在系统 Prompt 中强约束:**只依据参考资料作答;资料中没有的信息必须明确拒答,并标注来源编号**。
`examples/demo_rag.py` 内置一个"知识库里没有答案"的问题(货到付款),用于验证拒答行为。

## 4. 快速开始

```bash
git clone <your-repo-url> && cd ecommerce-ai-assistant
pip install -r requirements.txt

# 离线即可跑通以下三个演示(无需 API key)
python examples/demo_chunking.py     # 切片对比
python -m evaluation.evaluate        # 检索命中率评测
python examples/demo_prompts.py      # 场景化 Prompt 体系

# 接入真实生成:复制 .env.example 为 .env,填入 DEEPSEEK_API_KEY
python examples/demo_rag.py          # RAG 端到端(带来源标注 + 拒答)
```

> 未配置 key 时,生成侧自动降级为 `EchoLLM`,会打印**最终拼装好的完整 Prompt**,
> 方便你直观看到"喂给模型的上下文和约束到底长什么样"。

## 5. 场景化 Prompt 工程(项目二)

不是"会写一句 Prompt",而是一套**可复用、可版本管理的结构化指令体系**:

```
StructuredPrompt = 角色设定(Role) + 任务分解(Task) + 输出格式(Format) + 边界约束(Constraint)
```

以旗舰场景**亚马逊 Listing 生成**为例,四段式指令强制模型:分四步产出 Title / 五点描述 /
产品描述;严格输出 JSON;规避亚马逊违禁词(`best`/`cheapest`/`100% guarantee`);
禁止虚构参数外的功能。另两个场景为**客服英文邮件自动回复**与**多语言商品文案本地化**。

> 复现:`python examples/demo_prompts.py`

## 6. 目录结构

```
ecommerce-ai-assistant/
├── src/
│   ├── chunking.py        # ① 切片策略(定长 vs 结构感知)+ 对比指标
│   ├── retrieval.py       # ② 混合检索(向量+BM25+RRF)+ Rerank,后端可插拔
│   ├── llm.py             # DeepSeek 客户端(OpenAI 兼容)+ 离线降级
│   ├── rag_pipeline.py    # ③ 主链路 + 防幻觉 Prompt
│   └── prompts/           # 场景化结构化 Prompt 体系
├── evaluation/            # 检索命中率评测集 + 脚本
├── examples/              # 三个可离线运行的演示
├── data/sample_policy.md  # 示例知识库文档
└── docs/BLOG.md           # 配套技术博客草稿
```

## 7. 从 Demo 到生产的接入点

- **向量后端**:给 `HybridRetriever(embed_fn=...)` 传入 BGE-M3 / DeepSeek embedding 函数;
- **Rerank 后端**:给 `HybridRetriever(rerank_fn=...)` 传入 Cross-Encoder(如 `bge-reranker-v2-m3`)或 Cohere Rerank;
- **向量库**:把内存检索替换为 Chroma / pgvector,接口不变;
- **服务化**:用 FastAPI 暴露 `/ask` 与 `/generate` 两个端点。

---

*本项目为个人 AI 工程化能力展示,示例数据均为虚构,不代表任何真实平台规则。*
