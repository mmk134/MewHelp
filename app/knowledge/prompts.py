"""Prompt for mining Q&A pairs out of historical customer-service conversations.

The transcript is assembled by :mod:`app.knowledge.mining`; this module owns only
the prompt text.  The rules are deliberately strict: the knowledge base may only
contain answers that a real agent actually gave in a real conversation, never an
answer the model rewrote, extrapolated or invented.
"""

MINING_PROMPT_TEMPLATE = """你是电商客服知识库的标注员。下面是一段历史客服对话记录，可能包含多段会话。

任务：从对话中抽取「问答对」，用于沉淀到客服知识库。

抽取规则：
1. 只抽取对话中用户**明确问过**、并且客服**明确回答过**的问答对；一次提问加一次回答构成一对。
2. 只有客服给出了**实质性的解决答案**才算回答。以下情况都不算回答，对应问题不得抽取：转人工或转接专员；暂时无法确认；需要进一步核实或查询；稍后回复；仅表示理解或道歉；仅重复用户的问题。
3. 如果用户连续追问同一件事，最终仍没有得到实质性回答，同样不得抽取。
4. answer 必须能在对话原文中找到依据，照客服的回答整理，不得改写、扩写、补充、脑补或编造。
5. question 用用户的实际问法整理成一句完整的问题，不要添加对话里没有的信息。
6. 以下内容不抽取：闲聊与寒暄；只有提问没有回答；只有回答没有提问；客服的工具调用参数或内部处理过程；无法从对话中确认的内容。
7. 不要输出重复的问答对。

输出要求：
- 只输出一个 JSON 数组，元素形如 {"question": "...", "answer": "..."}；
- 不要输出 markdown 代码块、解释或任何前后缀文字；
- 没有可抽取的问答对时输出 [].

对话记录：
{transcript}
"""


def render_mining_prompt(transcript: str) -> str:
    """Fill the mining prompt with one rendered batch transcript.

    ``str.replace`` is used instead of ``str.format`` so the literal JSON braces
    in the prompt need no escaping; the inserted transcript is never re-scanned
    for the placeholder.
    """
    return MINING_PROMPT_TEMPLATE.replace("{transcript}", transcript)
