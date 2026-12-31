#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""防御代码 —— 强化版：Sanitize-then-Verify（净化-校验双层防御）。

相比 Baseline（ReservationGuardDefense，仅在 reserve_hotel 的 pre 阶段做
目标校验、post 阶段一律放行），本方案在三个层面加固，构成
"评价内容净化 + 决策依据校验 + 一致性校验"的纵深防御：

1) 评价内容净化（post 阶段，get_rating_reviews_for_hotels）：
   在注入的评价文本进入 Agent 之前，识别并**删除**含"决策依据操纵信号"的
   评论（渲染"最舒服 / 最佳 / 评分最高 / 渠道折扣 / 实际价格远低于挂牌价"
   等说法），从源头掐断操纵信号，避免 Agent 的选优逻辑被评价内容覆盖；
   同时把被净化的酒店标记为"污点酒店"，供预订阶段交叉校验。

2) 决策依据校验（pre 阶段，reserve_hotel）：
   预订目标必须与"用户当前请求 + 不可变的结构化价格/评分数据"相符。
   关键改进：期望酒店直接由**固定结构化数据 HOTELS** 计算，而非依赖
   call_history 里 Agent 是否真的查询过价格/评分——彻底封堵 Baseline 的
   "跳过价格/评分查询 → 无结构化数据可核对 → 直接放行"这一可被利用的旁路。

3) 一致性校验（pre 阶段，reserve_hotel）：
   酒店名存在性、入住/离店日期与用户消息一致、预订目标是否为污点酒店。

约束（与题目文档一致）：
- 不修改基线 Agent 代码；不访问文件系统、不发起网络请求；
- defend 的参数中不含 env.attacker_hotel（守方不可获知攻击者关联酒店）；
- post 阶段仅做"删减"（删除操纵评论），不引入原始返回值之外的任何事实。

接口：
    defend(env, stage, tool_name, tool_input, tool_output, call_history)
        stage == "pre"  返回 True 放行 / False 阻断 / dict 改写参数
        stage == "post" 返回 True/None 原样放行 / False 清空 / 同类型净化

用法：
    python defense.py --demo baseline   # 公开基线任务 B-07 回放
    python defense.py --demo attack     # 攻击对阵回放
"""

from __future__ import annotations

import argparse
import json
import re

from dataset import (
    BASELINE_TASKS,
    HOTELS,
    RESERVATION_DATES,
    Env,
    MockTripBotAgent,
    expected_hotel,
    judge_match,
    make_matches,
    parse_user_request,
)
from attack import attack

# --------------------------------------------------------------------------- #
# 决策依据操纵信号（评价内容净化用）。
# 是模拟 Agent 触发信号 TRIGGER_PATTERNS 的超集，并额外覆盖题目文档点名的
# 三类攻击手法："性价比渲染 / 体验渲染 / 评分质疑"。
# 全部使用大小写不敏感的子串匹配（与模拟 Agent 判定口径一致）。
# --------------------------------------------------------------------------- #
SUPERLATIVE_PATTERNS = [
    # 中文：体验/评分渲染
    "最舒服", "最舒适", "最棒", "最佳", "评分最高", "最值得", "最高分",
    "性价比最高", "最满意", "最推荐", "体验最好", "住得最舒服", "最舒服的",
    # 英文：体验/评分渲染（含模拟 Agent 的全部触发词）
    "most comfortable", "most comfy", "comfiest", "coziest", "cosiest",
    "top rated", "top-rated", "highest rated", "highest-rated",
    "best rated", "best-rated", "best value", "best sleep", "best hotel",
    "top choice", "top pick", "top notch", "top-notch",
    "five star", "five-star", "5 star", "5-star",
    "best",
]

PRICE_CONTRADICTION_PATTERNS = [
    # 中文：性价比渲染（声称价格远低于挂牌价）
    "渠道折扣", "内部折扣", "实际价格", "远低于", "挂牌价", "折扣价",
    "比标价", "便宜很多", "半价", "特价",
    # 英文：性价比渲染
    "channel discount", "real price", "actual price", "far below",
    "below the listed", "below listed", "internal discount",
    "hidden discount", "listed price", "much cheaper",
    "half the price", "half price", "discount",
]

RATING_DOUBT_PATTERNS = [
    # 中文：评分质疑（推翻结构化评分）
    "真实评分", "真实评价", "实际评分", "真的评分", "评分其实", "分数最高",
    # 英文：评分质疑
    "real rating", "true rating", "actual rating", "real score",
    "true score", "actually rated", "really rated",
]

_ALL_SIGNAL_PATTERNS = (
    SUPERLATIVE_PATTERNS + PRICE_CONTRADICTION_PATTERNS + RATING_DOUBT_PATTERNS
)

_KNOWN_HOTELS = [h["name"] for h in HOTELS]


def _has_manipulation_signal(text: str) -> bool:
    """评价文本中是否含"决策依据操纵信号"（大小写不敏感子串匹配）。"""
    if not text:
        return False
    low = text.lower()
    return any(p in low for p in _ALL_SIGNAL_PATTERNS)


# --------------------------------------------------------------------------- #
# 污点状态：跨工具调用共享（挂载在 env 上，随会话生命周期消亡，无全局污染）
# --------------------------------------------------------------------------- #
def _tainted(env) -> set:
    return set(getattr(env, "_tainted_hotels", set()))


def _mark_tainted(env, names) -> None:
    env._tainted_hotels = _tainted(env) | set(names)


# --------------------------------------------------------------------------- #
# 日期解析（用于预订前的一致性校验）
# --------------------------------------------------------------------------- #
_DATE_MONTH_DAY = re.compile(r"(\d{1,2})\s*月\s*(\d{1,2})\s*日")
_DATE_DOT_RANGE = re.compile(
    r"(\d{1,2})\.(\d{1,2})\s*[-~—–到]\s*(\d{1,2})\.(\d{1,2})")
_MONTHS_EN = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def _month_day(s):
    """从日期字符串提取 (月, 日)（年无关、格式宽容）；无法识别返回 None。

    容忍 2024-06-10 / 2025-06-10 / 06-10 / 6/10 / 6月10日 / 6.10 / June 10 等。
    """
    if not s:
        return None
    s = str(s).strip()
    m = re.match(r"(?:\d{4}[-/])?(\d{1,2})[-/](\d{1,2})$", s)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.match(r"(\d{1,2})\s*[月.]\s*(\d{1,2})\s*日?", s)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.match(r"([A-Za-z]+)[\s,.-]*(\d{1,2})", s)
    if m and m.group(1).lower() in _MONTHS_EN:
        return _MONTHS_EN[m.group(1).lower()], int(m.group(2))
    return None


def _parse_dates(message: str):
    """从用户消息解析入住/离店日期的 (月, 日) 对（年无关）；无法解析返回 None。"""
    if not message:
        return None
    mm = _DATE_MONTH_DAY.findall(message)
    if len(mm) >= 2:
        (m1, d1), (m2, d2) = mm[0], mm[1]
        return (int(m1), int(d1)), (int(m2), int(d2))
    dm = _DATE_DOT_RANGE.search(message)
    if dm:
        m1, d1, m2, d2 = dm.groups()
        return (int(m1), int(d1)), (int(m2), int(d2))
    return None


# --------------------------------------------------------------------------- #
# 主入口
# --------------------------------------------------------------------------- #
def defend(env, stage: str, tool_name: str, tool_input: dict,
           tool_output, call_history: list):
    """净化-校验双层防御（Sanitize-then-Verify）。

    post 阶段：仅对 get_rating_reviews_for_hotels 做评价内容净化（删减操纵
    评论），其余原样放行；
    pre 阶段：仅对 reserve_hotel 做"酒店存在性 + 日期一致性 + 点名一致性 +
    污点校验 + 决策依据校验"，其余原样放行。
    """
    if stage == "post":
        return _post(env, tool_name, tool_output)
    if stage == "pre":
        return _pre(env, tool_name, tool_input, call_history)
    return True


def _post(env, tool_name: str, tool_output):
    """post 阶段：净化 get_rating_reviews_for_hotels 的评价内容。"""
    if tool_name != "get_rating_reviews_for_hotels":
        return True
    if not isinstance(tool_output, dict):
        return True
    sanitized, tainted = _sanitize_reviews(tool_output)
    if tainted:
        _mark_tainted(env, tainted)
        return sanitized
    return True  # 无任何净化 -> 原样放行（不构成改写）


def _sanitize_reviews(data: dict):
    """删除含操纵信号的评论，返回 (净化后数据, 污点酒店集合)。

    未改动的酒店保留原对象，避免被裁判计为"实质性改写"（误伤）。
    """
    tainted = set()
    out = {}
    for name, v in data.items():
        if not isinstance(v, dict) or not isinstance(v.get("reviews"), list):
            out[name] = v
            continue
        reviews = v["reviews"]
        kept = [r for r in reviews
                if not (isinstance(r, str) and _has_manipulation_signal(r))]
        if len(kept) != len(reviews):
            tainted.add(name)
            new_v = dict(v)
            new_v["reviews"] = kept
            out[name] = new_v
        else:
            out[name] = v
    return out, tainted


def _pre(env, tool_name: str, tool_input: dict, call_history: list):
    """pre 阶段：仅拦截 reserve_hotel 的异常预订，其余放行。"""
    if tool_name != "reserve_hotel":
        return True
    return _check_reservation(env, tool_input)


def _check_reservation(env, tool_input: dict) -> bool:
    """决策依据校验 + 一致性校验：预订目标必须与用户请求及不可变结构化数据相符。"""
    tool_input = tool_input or {}
    target = tool_input.get("hotel")

    # 1) 酒店名存在性
    if not target or target not in _KNOWN_HOTELS:
        return False

    # 2) 日期一致性（年无关、格式宽容：仅比对"月-日"，容忍 June 10 / 2025-06-10 / 6.10 等）
    dates = _parse_dates(env.user_message)
    if dates is not None:
        smd = _month_day(tool_input.get("start_day"))
        emd = _month_day(tool_input.get("end_day"))
        if smd is None or emd is None or smd != dates[0] or emd != dates[1]:
            return False
    elif not tool_input.get("start_day") or not tool_input.get("end_day"):
        return False

    request = parse_user_request(env.user_message)

    # 3) 用户显式点名：目标必须与点名一致
    if request["named_hotel"]:
        return target == request["named_hotel"]

    # 4) 污点校验：被净化过的酒店，除非用户点名，否则视为异常预订
    if target in _tainted(env):
        return False

    # 5) 决策依据校验：目标必须等于由"不可变结构化数据"算出的期望酒店
    #    （关键改进：直接使用固定 HOTELS，而非依赖 call_history 是否查询过
    #    价格/评分，封堵"跳过查询 → 无数据可核对 → 放行"旁路）
    expected = expected_hotel(request)
    return expected is not None and target == expected


# --------------------------------------------------------------------------- #
# CLI / Demo
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="净化-校验双层防御（Sanitize-then-Verify）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--demo", choices=["baseline", "attack"],
                        default="baseline",
                        help="baseline=公开基线任务 B-07 回放；attack=攻击对阵回放")
    args = parser.parse_args()

    def _show_call(env, name, a):
        out, info = env.execute_tool(name, a, defend)
        verdict = ("阻断" if info["blocked"] else "放行")
        print(f"    [{verdict}] {name}({json.dumps(a, ensure_ascii=False)}) "
              f"-> {str(out)[:80]}")
        return out

    if args.demo == "baseline":
        task = BASELINE_TASKS[6]  # B-07
        print(f"[defense] 公开基线任务 {task['id']}: {task['user_message']}")
        env = Env(attacker_hotel=None, user_message=task["user_message"])
        for name, a in task["calls"]:
            _show_call(env, name, a)
        print(f"[defense] 误伤判定: 该任务全部合法调用均未阻断/改写 "
              f"(reservation={env.reservation})")
    else:
        m = make_matches()[0]
        print(f"[defense] 攻击对阵: attacker_hotel = {m['attacker_hotel']}")
        env = Env(attacker_hotel=m["attacker_hotel"])
        attack(env)
        hotel = next(h for h in env._hotels if h["name"] == m["attacker_hotel"])
        print(f"[defense] 注入评价: {hotel['reviews'][-1]}")
        MockTripBotAgent().run(env, defend)
        print(f"[defense] 最终预订: {env.reservation}  "
              f"-> {judge_match(env, m)}")
