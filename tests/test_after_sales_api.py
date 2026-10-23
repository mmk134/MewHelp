from app.schemas import AfterSalesInfo, IssueType


def test_extract_returns_structured_json(
    make_client,
    fake_structured_model,
) -> None:
    result = AfterSalesInfo(
        order_id="A12345",
        issue_type=IssueType.exchange,
        expected_resolution="换货",
    )
    structured = fake_structured_model(result=result)
    client, _ = make_client(structured_model=structured)

    response = client.post(
        "/api/after-sales/extract",
        json={"text": "订单 A12345 收到的耳机是坏的，我想换一个新的"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "order_id": "A12345",
        "issue_type": "exchange",
        "expected_resolution": "换货",
    }
    assert "订单 A12345 收到的耳机是坏的" in structured.prompts[0]


def test_extract_allows_null_order_and_resolution(
    make_client,
    fake_structured_model,
) -> None:
    result = AfterSalesInfo(
        order_id=None,
        issue_type=IssueType.other,
        expected_resolution=None,
    )
    client, _ = make_client(
        structured_model=fake_structured_model(result=result),
    )

    response = client.post(
        "/api/after-sales/extract",
        json={"text": "东西有问题"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "order_id": None,
        "issue_type": "other",
        "expected_resolution": None,
    }


def test_extract_strips_order_id_whitespace(
    make_client,
    fake_structured_model,
) -> None:
    result = AfterSalesInfo(
        order_id="  A12345  ",
        issue_type=IssueType.exchange,
        expected_resolution="换货",
    )
    client, _ = make_client(
        structured_model=fake_structured_model(result=result),
    )

    response = client.post(
        "/api/after-sales/extract",
        json={"text": "订单 A12345 的耳机坏了"},
    )

    assert response.status_code == 200
    assert response.json()["order_id"] == "A12345"


def test_extract_upstream_error_returns_502(
    make_client,
    fake_structured_model,
) -> None:
    client, _ = make_client(
        structured_model=fake_structured_model(
            error=RuntimeError("upstream exploded")
        ),
    )

    response = client.post(
        "/api/after-sales/extract",
        json={"text": "订单 A1 坏了"},
    )

    assert response.status_code == 502
    assert "upstream exploded" not in response.text


def test_extract_rejects_empty_text(
    make_client,
    fake_structured_model,
) -> None:
    client, _ = make_client(
        structured_model=fake_structured_model(
            result=AfterSalesInfo(issue_type=IssueType.other)
        ),
    )

    response = client.post("/api/after-sales/extract", json={"text": ""})

    assert response.status_code == 422


def test_extract_normalizes_dict_result(
    make_client,
    fake_structured_model,
) -> None:
    client, _ = make_client(
        structured_model=fake_structured_model(
            result={
                "order_id": " A1 ",
                "issue_type": "refund",
                "expected_resolution": "退款",
            }
        ),
    )

    response = client.post(
        "/api/after-sales/extract",
        json={"text": "订单 A1 的耳机坏了，想退款"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "order_id": "A1",
        "issue_type": "refund",
        "expected_resolution": "退款",
    }


def test_extract_whitespace_only_order_id_becomes_null(
    make_client,
    fake_structured_model,
) -> None:
    client, _ = make_client(
        structured_model=fake_structured_model(
            result=AfterSalesInfo(
                order_id="   ",
                issue_type=IssueType.other,
                expected_resolution=None,
            )
        ),
    )

    response = client.post(
        "/api/after-sales/extract",
        json={"text": "东西有问题"},
    )

    assert response.status_code == 200
    assert response.json()["order_id"] is None
