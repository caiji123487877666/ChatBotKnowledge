#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
智能客服接入示例
================
把知识库接进客服机器人的完整流程：

    用户消息 → 检索 → 相关性门槛 → 拼 prompt → 调大模型 → 回复
                          ↓ 低于门槛
                       转人工

依赖只有 kb_client.py（复制到你的项目里），不需要 torch / chromadb。
大模型调用留在 call_llm()，换成你自己的模型即可。

接入位置：在你收到用户消息、准备调大模型之前，把原来的「直接问模型」
换成 answer()，再根据返回的 action 决定直接回复还是转人工。

自测:
    python example_customer_service.py
"""

from __future__ import annotations

from kb_client import KBError, search

# 相关性门槛：低于此值不回答，直接转人工。
# 实测分布（5 条样本，bge-base-zh-v1.5）：
#   无关问题（今天天气）        0.337
#   知识库里没有答案（发票怎么开）  0.439
#   有答案但首条是错块（最多能赔多少）0.553
#   首条即答案（投诉时限 / 退货）  0.633 / 0.657
# 取 0.56 是为了拦住那个 0.553 的错块，但离正确答案只有 0.07 余量，
# 属于偏保守的小样本校准值，上线前必须用自己的真实会话数据重调。
# 代价是可能误转一部分本可回答的问题；客服场景里这个代价小于答错。
MIN_SIMILARITY = 0.56

# 知识库明确没有答案时的兜底话术
TRANSFER_REPLY = "这个问题我需要为您转接人工客服，请稍候。"
# 知识库服务不可用时的兜底话术
UNAVAILABLE_REPLY = "系统繁忙，已为您转接人工客服。"

SYSTEM_PROMPT = """你是商城客服，只能依据【资料】回答，不得编造。

规则：
1. 先判断【资料】是否真的回答了这个具体问题。只是提到相关词语、但没给出答案的，
   同样回答「这个问题我需要为您转接人工客服，请稍候」，不得顺着资料编一个答案。
2. 涉及金额、时限、比例、期限，必须与原文一致，不要换算、不要四舍五入。
3. 回答控制在三句话内，先给结论，再给依据的条款位置。
4. 客户情绪激烈时，先共情一句，再给结论。"""


def retrieve(question: str, topk: int = 3) -> list[dict]:
    """检索并剔除低相关内容。留下的才允许进入 prompt。"""
    hits = search(question, topk=topk, parent=True)
    return [h for h in hits if (h["similarity"] or 0.0) >= MIN_SIMILARITY]


def build_prompt(question: str, hits: list[dict], history: str = "") -> str:
    """拼上下文。用 parent_text（整章）而不是叶子块，避免模型只看到半句话。"""
    blocks = []
    for hit in hits:
        body = hit.get("parent_text") or hit["text"]
        blocks.append(f"【资料{hit['rank']}】{hit['path']}\n{body}")
    return (
        f"【资料】\n{chr(10).join(blocks)}\n\n"
        f"【近期对话】\n{history or '无'}\n\n"
        f"【客户问题】\n{question}"
    )


def call_llm(system: str, user: str) -> str:
    """换成你的模型调用，例如：

        from openai import OpenAI
        resp = OpenAI().chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            temperature=0,
        )
        return resp.choices[0].message.content

    这里留空实现，是为了让整个流程在没有 API key 时也能跑通、能自测。
    """
    raise NotImplementedError("请把这里换成你的大模型调用")


def answer(question: str, history: str = "") -> dict:
    """客服主入口。返回 dict，调用方只看 reply 和 action。

    action == "answer"   正常回答，sources 里有依据
    action == "transfer" 转人工，reply 是给客户的兜底话术
    """
    try:
        hits = retrieve(question)
    except KBError:
        # 服务没起或超时：宁可转人工，也不要让模型凭空编一个答案
        return {"reply": UNAVAILABLE_REPLY, "action": "transfer",
                "reason": "知识库不可用", "sources": []}

    if not hits:
        return {"reply": TRANSFER_REPLY, "action": "transfer",
                "reason": "无相关内容", "sources": []}

    prompt = build_prompt(question, hits, history)
    reply = call_llm(SYSTEM_PROMPT, prompt)
    return {
        "reply": reply,
        "action": "answer",
        "sources": [{"path": h["path"], "similarity": h["similarity"]} for h in hits],
    }


def _demo() -> int:
    cases = [
        "投诉处理结论时限是多久",
        "东西买回来不想要了能退吗",
        "最多能赔客户多少钱",
        "发票怎么开",
        "今天天气怎么样",
    ]
    for question in cases:
        print(f"\n客户：{question}")
        try:
            hits = retrieve(question)
        except KBError as exc:
            print(f"  [降级] {exc}")
            continue
        if not hits:
            print(f"  客服（转人工）：{TRANSFER_REPLY}")
            continue
        top = hits[0]
        print(f"  命中 {len(hits)} 条，首选 sim={top['similarity']} | {top['path']}")
        print(f"  待发送 prompt {len(build_prompt(question, hits))} 字")
    print("\n流程跑通。把 call_llm() 换成你的模型调用即可上线。")
    return 0


if __name__ == "__main__":
    raise SystemExit(_demo())
