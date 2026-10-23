from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.messages.utils import (
    count_tokens_approximately,
    trim_messages,
)


class ContextBudgetError(ValueError):
    pass


def required_fixed_tokens(system_prompt: str, user_input: str) -> int:
    return count_tokens_approximately(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_input),
        ]
    )


def build_chat_messages(
    *,
    system_prompt: str,
    history: list[BaseMessage],
    user_input: str,
    context_tokens: int,
    max_output_tokens: int,
) -> list[BaseMessage]:
    input_budget = context_tokens - max_output_tokens
    fixed_tokens = required_fixed_tokens(system_prompt, user_input)

    if fixed_tokens > input_budget:
        raise ContextBudgetError(
            f"current input requires {fixed_tokens} tokens, "
            f"but only {input_budget} are available"
        )

    remaining = input_budget - fixed_tokens
    trimmed: list[BaseMessage] = []
    if history and remaining > 0:
        trimmed = trim_messages(
            history,
            max_tokens=remaining,
            token_counter="approximate",
            strategy="last",
            allow_partial=False,
            start_on="human",
            include_system=False,
        )

    return [
        SystemMessage(content=system_prompt),
        *trimmed,
        HumanMessage(content=user_input),
    ]
