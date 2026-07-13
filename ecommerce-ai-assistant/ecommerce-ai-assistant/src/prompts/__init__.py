"""
场景化结构化 Prompt 工程 (Structured Prompt System)
==================================================

项目二。核心不是"会写一句 prompt",而是一套**结构化指令体系**:

    角色设定 (Role)  +  任务分解 (Task)  +  输出格式 (Format)  +  边界约束 (Constraint)

每个业务场景 = 一个继承 StructuredPrompt 的模板类,参数化生成,
可复用、可版本管理、可 A/B。三个跨境电商实战场景:

  1. AmazonListingPrompt   —— 根据商品参数生成符合 SEO、含关键词的五点描述 + 产品描述(旗舰)
  2. CustomerServicePrompt —— 售前/售后英文邮件专业、礼貌自动回复
  3. TranslationPrompt     —— 中文商品详情翻译成符合目标市场语言习惯的英文
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


# ========================================================================== #
# 基类:四段式结构化指令。这是整个"体系化"的核心抽象。
# ========================================================================== #
@dataclass
class StructuredPrompt:
    """
    结构化指令基类。四段式,强制每个场景都想清楚:
    我是谁(role)、要干什么且分几步(task)、产出长什么样(output_format)、
    什么绝对不能做(constraints)。
    """
    role: str = ""                                  # 角色设定
    task: str = ""                                  # 任务(含分解步骤)
    output_format: str = ""                         # 输出格式约定
    constraints: List[str] = field(default_factory=list)  # 边界/红线

    def render_system(self) -> str:
        """把四段拼成一个带 # 小标题的 system prompt(结构清晰,模型更好遵循)。"""
        parts = [f"# 角色\n{self.role}", f"# 任务\n{self.task}"]
        if self.output_format:
            parts.append(f"# 输出格式\n{self.output_format}")
        if self.constraints:
            # 约束逐条列成 bullet,便于模型逐条对照
            rules = "\n".join(f"- {c}" for c in self.constraints)
            parts.append(f"# 边界约束（必须严格遵守）\n{rules}")
        return "\n\n".join(parts)

    def render_user(self, **kwargs) -> str:
        # 由各场景子类实现:把业务参数拼成本轮 user 输入
        raise NotImplementedError


# ========================================================================== #
# 场景一:亚马逊 Listing 生成(旗舰)
# ========================================================================== #
class AmazonListingPrompt(StructuredPrompt):
    def __init__(self, marketplace: str = "US"):
        # 在构造函数里把四段"固化"好;不同站点(US/UK/DE)可参数化
        super().__init__(
            role=(
                f"你是资深亚马逊 {marketplace} 站运营与 SEO 文案专家,"
                "熟悉 A9 搜索算法、类目关键词分布与买家阅读习惯。"
            ),
            # 任务分解成 4 步,强制模型按结构产出,而不是随意发挥
            task=(
                "根据给定的商品参数,产出一套完整的 Listing 文案,分四步:\n"
                "1) 提炼核心卖点与目标关键词(区分主关键词/长尾词);\n"
                "2) 写 Title(≤200 字符,含主关键词,不堆砌);\n"
                "3) 写 5 条 Bullet Points(五点描述),每条一个卖点,首词大写强调;\n"
                "4) 写一段 Product Description,场景化、有画面感,自然融入长尾词。"
            ),
            # 强制 JSON 输出,方便下游程序直接解析入库
            output_format=(
                "严格输出 JSON,字段:\n"
                "{\n"
                '  "title": str,\n'
                '  "bullet_points": [str, str, str, str, str],\n'
                '  "description": str,\n'
                '  "keywords": {"primary": [str], "long_tail": [str]}\n'
                "}\n"
                "不要输出 JSON 以外的任何解释性文字。"
            ),
            # 边界约束:合规红线 + 反堆砌 + 防虚构 + 长度限制
            constraints=[
                "所有文案使用目标市场语言(US=英文),符合当地表达习惯,不要中式英语。",
                "禁止使用亚马逊违禁词:best、cheapest、100% guarantee、FDA approved 等绝对化/合规风险词。",
                "关键词自然融入,禁止关键词堆砌(keyword stuffing)。",
                "只依据给定参数,参数中没有的功能/认证一律不得虚构。",
                "Title 不得超过 200 字符,单条 Bullet 不得超过 250 字符。",
            ],
        )

    def render_user(
        self,
        product_name: str,
        category: str,
        features: List[str],
        target_keywords: List[str] | None = None,
        audience: str = "",
    ) -> str:
        # 把商品参数整理成清晰的字段化输入,模型据此生成
        feats = "\n".join(f"- {f}" for f in features)
        kw = "、".join(target_keywords) if target_keywords else "(未提供,请自行提炼)"
        aud = audience or "(未指定,面向大众消费者)"
        return (
            f"【商品名称】{product_name}\n"
            f"【类目】{category}\n"
            f"【目标人群】{aud}\n"
            f"【已知参数/卖点】\n{feats}\n"
            f"【建议关键词】{kw}\n\n"
            "请按任务要求生成 Listing。"
        )


# ========================================================================== #
# 场景二:客服邮件自动回复
# ========================================================================== #
class CustomerServicePrompt(StructuredPrompt):
    def __init__(self):
        super().__init__(
            role="你是跨境电商英文客服主管,语气专业、礼貌、有同理心,擅长安抚情绪并推进问题解决。",
            # 回复邮件的固定结构:共情 -> 回应 -> 方案 -> 收尾
            task=(
                "根据买家来信和订单信息,起草一封英文回复邮件,分步骤:\n"
                "1) 共情/致谢开场;2) 正面回应核心诉求;3) 给出明确的下一步方案与时间预期;"
                "4) 礼貌收尾并留出后续沟通渠道。"
            ),
            output_format="输出完整英文邮件正文,含称呼与署名占位符 [Your Name] / [Store Name],不要额外解释。",
            constraints=[
                "全程英文,语气 warm & professional,避免推诿和模板腔。",
                "不得承诺无法兑现的事项(如无条件全额退款),涉及政策以给定信息为准。",
                "退换货/物流问题需给出具体可执行的下一步,而非空话。",
                "邮件长度控制在 120–180 词。",
            ],
        )

    def render_user(self, inquiry_type: str, customer_message: str, order_info: str = "") -> str:
        # 咨询类型 + 订单信息 + 买家原文,三样喂给模型
        return (
            f"【咨询类型】{inquiry_type}  (售前咨询 / 退换货 / 物流查询 …)\n"
            f"【订单信息】{order_info or '(无)'}\n"
            f"【买家来信】\n{customer_message}\n\n"
            "请起草回复邮件。"
        )


# ========================================================================== #
# 场景三:多语言商品文案翻译(本地化)
# ========================================================================== #
class TranslationPrompt(StructuredPrompt):
    def __init__(self, target_lang: str = "English", target_market: str = "US"):
        super().__init__(
            # 强调"本地化专家"而非"翻译",引导模型意译而非直译
            role=f"你是精通 {target_market} 市场的本地化(localization)文案专家,而不仅是逐字翻译。",
            task=(
                "把中文商品详情转写为 " + target_lang + ",要求:\n"
                "1) 传达原意而非直译;2) 符合目标市场表达习惯与营销语感;"
                "3) 保留并本地化关键规格/单位(如厘米→inch)。"
            ),
            output_format="直接输出译文,保持原文的分段/要点结构,不要附加说明。",
            constraints=[
                "本地化优先于字面对应,杜绝机翻腔和中式表达。",
                "单位、尺码、电压等按目标市场标准换算或标注。",
                "不得增删原文承诺的功能或认证信息。",
                "遵守目标平台文案规范(如亚马逊禁用绝对化用词)。",
            ],
        )

    def render_user(self, source_text: str) -> str:
        return f"【待翻译中文商品详情】\n{source_text}\n\n请输出本地化译文。"


# 便于外部按名字取用(如做成下拉选择、路由分发)
SCENARIOS = {
    "amazon_listing": AmazonListingPrompt,
    "customer_service": CustomerServicePrompt,
    "translation": TranslationPrompt,
}
