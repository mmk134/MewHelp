from app.tools.mock_data import query_logistics, query_order, query_product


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
