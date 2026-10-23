import asyncio

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


class SessionStore:
    def __init__(self) -> None:
        self._histories: dict[str, list[BaseMessage]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def lock_for(self, conversation_id: str) -> asyncio.Lock:
        lock = self._locks.get(conversation_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[conversation_id] = lock
        return lock

    def history(self, conversation_id: str) -> list[BaseMessage]:
        return list(self._histories.get(conversation_id, []))

    def commit_turn(
        self,
        conversation_id: str,
        user_message: HumanMessage,
        assistant_message: AIMessage,
    ) -> None:
        history = self._histories.setdefault(conversation_id, [])
        history.extend([user_message, assistant_message])

    def clear(self) -> None:
        self._histories.clear()
        self._locks.clear()
