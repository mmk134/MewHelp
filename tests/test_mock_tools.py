import pytest
from pydantic import ValidationError

from app.tools.mock_data import query_logistics, query_order, query_product
from app.tools.schemas import (
    QueryFAQInput,
    QueryLogisticsInput,
    QueryOrderInput,
    QueryProductInput,
)

_CARRIER_PREFIX = {"顺丰速运": "SF", "中通快递": "ZT", "圆通速递": "YT"}


def test_mock_tools_are_deterministic() -> None:
    first = query_order.invoke({"order_id": "1001"})
    second = query_order.invoke({"order_id": "1001"})
    assert first == second
    assert first["order_id"] == "1001"
    assert {"status", "items", "total", "created_at"} <= set(first)


def test_product_and_logistics_have_business_fields() -> None:
    product = query_product.invoke({"product_id": "P200"})
    logistics = query_logistics.invoke({"order_id": "1001"})
    assert product["product_id"] == "P200"
    assert {"name", "price", "stock", "specs"} <= set(product)
    assert logistics["order_id"] == "1001"
    assert {"carrier", "tracking_no", "status", "latest_event", "events"} <= set(
        logistics
    )
    assert logistics["events"]


def test_all_tools_are_deterministic() -> None:
    assert query_order.invoke({"order_id": "1001"}) == query_order.invoke(
        {"order_id": "1001"}
    )
    assert query_product.invoke({"product_id": "P200"}) == query_product.invoke(
        {"product_id": "P200"}
    )
    assert query_logistics.invoke({"order_id": "1001"}) == query_logistics.invoke(
        {"order_id": "1001"}
    )


def test_different_ids_produce_different_output() -> None:
    assert query_order.invoke({"order_id": "1001"}) != query_order.invoke(
        {"order_id": "1002"}
    )
    assert query_logistics.invoke({"order_id": "1001"}) != query_logistics.invoke(
        {"order_id": "1002"}
    )


def test_order_1001_is_in_transit() -> None:
    order = query_order.invoke({"order_id": "1001"})
    logistics = query_logistics.invoke({"order_id": "1001"})
    assert order["status"] == "运输中"
    assert logistics["status"] == "运输中"


def test_schemas_reject_empty_ids() -> None:
    with pytest.raises(ValidationError):
        QueryOrderInput(order_id="")
    with pytest.raises(ValidationError):
        QueryProductInput(product_id="")
    with pytest.raises(ValidationError):
        QueryLogisticsInput(order_id="")
    with pytest.raises(ValidationError):
        QueryFAQInput(query="")


def test_faq_limit_bounds() -> None:
    with pytest.raises(ValidationError):
        QueryFAQInput(query="退货", limit=0)
    with pytest.raises(ValidationError):
        QueryFAQInput(query="退货", limit=6)
    assert QueryFAQInput(query="退货", limit=5).limit == 5


def test_tracking_prefix_matches_carrier() -> None:
    carriers_seen: set[str] = set()
    for order_id in (str(i) for i in range(1001, 1031)):
        logistics = query_logistics.invoke({"order_id": order_id})
        carriers_seen.add(logistics["carrier"])
        assert logistics["tracking_no"].startswith(
            _CARRIER_PREFIX[logistics["carrier"]]
        )
    assert carriers_seen == {"顺丰速运", "中通快递", "圆通速递"}


def test_logistics_events_are_ordered() -> None:
    for order_id in ["1001", "1002", "1003", "1004", "1005"]:
        logistics = query_logistics.invoke({"order_id": order_id})
        events = logistics["events"]
        assert events
        times = [event["time"] for event in events]
        assert times == sorted(times)


def test_logistics_consistent_with_order_status() -> None:
    for order_id in (str(i) for i in range(1001, 1021)):
        order = query_order.invoke({"order_id": order_id})
        logistics = query_logistics.invoke({"order_id": order_id})
        order_status = order["status"]
        if order_status in {"已完成", "待发货"}:
            assert logistics["status"] not in {"运输中", "正在派送"}
            assert all(
                "派送" not in event["event"] and "运输中" not in event["event"]
                for event in logistics["events"]
            )
        else:
            assert logistics["status"] == "运输中"
            assert any(
                "派送" in event["event"] or "运输中" in event["event"]
                for event in logistics["events"]
            )
