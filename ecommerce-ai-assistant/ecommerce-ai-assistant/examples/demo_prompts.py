"""
演示三:场景化结构化 Prompt(项目二)
    python examples/demo_prompts.py
展示"角色+任务+格式+约束"四段式指令如何参数化生成。
配置 DEEPSEEK_API_KEY 后可取消注释,直接看真实生成结果。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.prompts import AmazonListingPrompt, CustomerServicePrompt, TranslationPrompt
# from src.llm import get_llm

print("=" * 60)
print("场景一:亚马逊 Listing 生成(旗舰)")
print("=" * 60)
p = AmazonListingPrompt(marketplace="US")
system = p.render_system()
user = p.render_user(
    product_name="便携榨汁杯 Portable Blender",
    category="Kitchen & Dining > Blenders",
    features=["容量 380ml", "USB-C 充电,单次充电可用 15 次", "六叶不锈钢刀头",
              "防漏杯盖", "重量 380g,可随身携带"],
    target_keywords=["portable blender", "personal blender", "usb rechargeable"],
    audience="健身 / 通勤 / 露营人群",
)
print("\n--- SYSTEM(结构化指令体系)---")
print(system)
print("\n--- USER(参数化输入)---")
print(user)

print("\n" + "=" * 60)
print("场景二:客服邮件自动回复")
print("=" * 60)
cs = CustomerServicePrompt()
print(cs.render_user(
    inquiry_type="退换货",
    customer_message="The blender stopped working after 3 days. I want a refund.",
    order_info="Order #114-2278, 便携榨汁杯, 已过 3 天,在保修期内",
)[:300])

print("\n" + "=" * 60)
print("场景三:多语言商品文案翻译")
print("=" * 60)
tr = TranslationPrompt(target_lang="English", target_market="US")
print(tr.render_user("这款便携榨汁杯容量380毫升,充电一次可榨15次,六叶刀头,出行必备。")[:200])

# —— 配置了 key 就能直接看真实生成 ——
# llm = get_llm()
# print(llm.chat(system, user))
