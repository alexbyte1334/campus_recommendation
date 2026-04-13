"""
推荐任务中的 item 列表（与 02_build_dataset / 导出 / deploy 一致）。

餐饮、交通不作为推荐项；用户侧模型输入为「占个人总支出比例」在全样本上的分档
`food_consumption_tier` / `transport_consumption_tier`，取值 **-1 / 0 / 1**（低/中/高）。
`food_spend` / `transportation_spend` 仍写入 user_features 供演示饼图；塔模型用户数值维为分档 **-1/0/1**，不再把两笔金额作为输入。
"""

from __future__ import annotations

# 问卷原始列名
RECOMMENDATION_ITEM_COLS: tuple[str, ...] = (
    "books_supplies",
    "entertainment",
    "personal_care",
    "technology",
    "health_wellness",
    "miscellaneous",
)

USER_BEHAVIOR_SPEND_COLS: tuple[str, ...] = ("food", "transportation")
