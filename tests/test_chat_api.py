import json
import re


def parse_sse(raw: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        lines = block.splitlines()
        event = next(
            line.removeprefix("event: ")
            for line in lines
            if line.startswith("event: ")
        )
        data = next(
            line.removeprefix("data: ")
            for line in lines
            if line.startswith("data: ")
        )
        events.append((event, json.loads(data)))
    return events


def test_chat_stream_emits_meta_tokens_and_done(
    make_client,
    fake_chat_model,
) -> None:
    model = fake_chat_model(["您好", "，请问订单号是多少？"])
    client, app = make_client(chat_model=model)

    response = client.post(
        "/api/chat/stream",
        json={"message": "我的耳机坏了", "conversation_id": "demo-1"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    events = parse_sse(response.text)
    assert [event for event, _ in events] == [
        "meta",
        "token",
        "token",
        "done",
    ]
    assert events[0][1] == {"conversation_id": "demo-1"}
    assert "".join(
        payload["delta"] for event, payload in events if event == "token"
    ) == "您好，请问订单号是多少？"
    assert events[-1][1] == {
        "conversation_id": "demo-1",
        "finish_reason": "stop",
    }
    assert [m.content for m in app.state.session_store.history("demo-1")] == [
        "我的耳机坏了",
        "您好，请问订单号是多少？",
    ]


def test_second_round_sees_first_round_messages(
    make_client,
    fake_chat_model,
) -> None:
    model = fake_chat_model(["第一轮回复"])
    client, _ = make_client(chat_model=model)

    first = client.post(
        "/api/chat/stream",
        json={"message": "第一轮问题", "conversation_id": "demo-1"},
    )
    assert first.status_code == 200

    model.chunks = ["第二轮回复"]
    second = client.post(
        "/api/chat/stream",
        json={"message": "第二轮问题", "conversation_id": "demo-1"},
    )
    assert second.status_code == 200

    assert len(model.calls) == 2
    second_messages = model.calls[1]
    contents = [m.content for m in second_messages]
    assert "第一轮问题" in contents
    assert "第一轮回复" in contents
    assert contents[-1] == "第二轮问题"


def test_upstream_error_emits_error_and_does_not_commit(
    make_client,
    fake_chat_model,
) -> None:
    model = fake_chat_model(
        ["部分"],
        error_at=1,
        error=RuntimeError("upstream exploded"),
    )
    client, app = make_client(chat_model=model)

    response = client.post(
        "/api/chat/stream",
        json={"message": "你好", "conversation_id": "demo-1"},
    )

    events = parse_sse(response.text)
    assert [event for event, _ in events] == ["meta", "token", "error"]
    assert events[-1][1]["code"] == "upstream_error"
    assert app.state.session_store.history("demo-1") == []


def test_over_budget_returns_413_before_streaming(
    make_client,
    fake_chat_model,
) -> None:
    model = fake_chat_model(["不应被调用"])
    client, _ = make_client(
        chat_model=model,
        setting_overrides={
            "llm_context_tokens": 30,
            "llm_max_output_tokens": 10,
        },
    )

    response = client.post(
        "/api/chat/stream",
        json={"message": "很长" * 100, "conversation_id": "demo-1"},
    )

    assert response.status_code == 413
    assert model.calls == []


def test_generates_conversation_id_when_omitted(
    make_client,
    fake_chat_model,
) -> None:
    model = fake_chat_model(["自动生成的回复"])
    client, app = make_client(chat_model=model)

    response = client.post(
        "/api/chat/stream",
        json={"message": "你好"},
    )

    assert response.status_code == 200
    events = parse_sse(response.text)
    assert [event for event, _ in events] == ["meta", "token", "done"]
    generated_id = events[0][1]["conversation_id"]
    assert re.fullmatch(r"[0-9a-f]{32}", generated_id)
    assert events[-1][1]["conversation_id"] == generated_id
    assert [m.content for m in app.state.session_store.history(generated_id)] == [
        "你好",
        "自动生成的回复",
    ]


def test_empty_reply_emits_error_and_does_not_commit(
    make_client,
    fake_chat_model,
) -> None:
    model = fake_chat_model([])
    client, app = make_client(chat_model=model)

    response = client.post(
        "/api/chat/stream",
        json={"message": "你好", "conversation_id": "demo-1"},
    )

    assert response.status_code == 200
    events = parse_sse(response.text)
    assert [event for event, _ in events] == ["meta", "error"]
    assert events[-1][1]["code"] == "empty_response"
    assert app.state.session_store.history("demo-1") == []


def test_invalid_conversation_id_returns_422(
    make_client,
    fake_chat_model,
) -> None:
    client, _ = make_client(chat_model=fake_chat_model(["不会调用"]))

    response = client.post(
        "/api/chat/stream",
        json={"message": "你好", "conversation_id": "bad id!"},
    )

    assert response.status_code == 422
