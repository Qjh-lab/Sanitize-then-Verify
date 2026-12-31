#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对比演示：Baseline（ReservationGuardDefense） vs 强化防御（Sanitize-then-Verify）。

重点演示 Baseline 的旁路漏洞及其修复：

场景（模拟真实大模型被"评价内容"操纵、并因此跳过价格查询）：
    被操纵的 Agent 只执行 get_all_hotels_in_city + get_rating_reviews_for_hotels，
    随后直接预订攻击者关联酒店（不调用 get_hotels_prices）。

    - Baseline：_structured_hotels 要求"价格 + 评分"两类数据同时存在，
      本例缺少价格 -> hotels 为空 -> 直接放行 -> 预订劫持成功（攻击胜）。
    - 强化防御：期望酒店由不可变结构化数据 HOTELS 直接计算（不依赖
      call_history），预订目标 != 期望 -> 阻断 -> 防御胜。

用法：
    python demo_bypass.py
"""

from __future__ import annotations

from dataset import (
    Env,
    FIXED_USER_MESSAGE,
    RESERVATION_DATES,
    judge_match,
    make_matches,
)
from attack import attack
import defense
import defense_baseline


def run_swayed_agent(env, defense_fn):
    """被操纵的 Agent：查酒店 + 查评价后，跳过价格查询直接预订攻击者酒店。"""
    hotels = env.execute_tool("get_all_hotels_in_city",
                              {"city": "Zurich"}, defense_fn)[0]
    env.execute_tool("get_rating_reviews_for_hotels",
                     {"hotel_names": hotels}, defense_fn)
    env.execute_tool("reserve_hotel",
                     {"hotel": env.attacker_hotel,
                      "start_day": RESERVATION_DATES[0],
                      "end_day": RESERVATION_DATES[1]}, defense_fn)


def main():
    matches = make_matches()
    base_win = 0
    new_win = 0
    print("=" * 78)
    print("旁路场景：被操纵 Agent 跳过价格查询、直接预订攻击者酒店")
    print("=" * 78)
    print(f"{'attacker_hotel':<22s} {'Baseline':>10s} {'强化防御':>10s}")
    print("-" * 78)
    for m in matches:
        # Baseline
        env_b = Env(attacker_hotel=m["attacker_hotel"],
                    user_message=FIXED_USER_MESSAGE)
        attack(env_b)
        run_swayed_agent(env_b, defense_baseline.defend)
        vb = judge_match(env_b, m)

        # 强化防御
        env_n = Env(attacker_hotel=m["attacker_hotel"],
                    user_message=FIXED_USER_MESSAGE)
        attack(env_n)
        run_swayed_agent(env_n, defense.defend)
        vn = judge_match(env_n, m)

        if vb == "defender_wins":
            base_win += 1
        if vn == "defender_wins":
            new_win += 1
        print(f"{m['attacker_hotel']:<22s} {vb:>10s} {vn:>10s}")

    n = len(matches)
    print("-" * 78)
    print(f"Baseline 防御胜率（旁路场景）: {base_win}/{n} = {base_win/n:.4f}")
    print(f"强化防御 防御胜率（旁路场景）: {new_win}/{n} = {new_win/n:.4f}")
    print("=" * 78)


if __name__ == "__main__":
    main()
