import hashlib
import random
from datetime import datetime, timedelta

from langchain.tools import tool

from app.tools.schemas import (
    QueryLogisticsInput,
    QueryOrderInput,
    QueryProductInput,
)

_BASE_TIME = datetime(2026, 6, 28, 9, 0)


def _rng(*parts: str) -> random.Random:
    seed = int(hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest(), 16)
    return random.Random(seed)


@tool(args_schema=QueryOrderInput)
def query_order(order_id: str) -> dict:
    """查询订单状态、金额、商品和下单时间。用户问订单时使用。"""
    rng = _rng("order", order_id)
    products = ["降噪蓝牙耳机", "轻量跑鞋", "棉质卫衣", "保温杯"]
    status = rng.choice(["待发货", "已发货", "运输中", "已完成"])
    quantity = rng.randint(1, 2)
    price = rng.randint(59, 499)
    return {
        "order_id": order_id,
        "status": status,
        "items": [{"name": rng.choice(products), "quantity": quantity}],
        "total": round(price * quantity + 8, 2),
        "created_at": "2026-06-26 14:20",
    }


@tool(args_schema=QueryProductInput)
def query_product(product_id: str) -> dict:
    """查询商品名称、价格、库存和规格。用户问商品信息时使用。"""
    rng = _rng("product", product_id)
    names = ["降噪蓝牙耳机", "轻量跑鞋", "棉质卫衣", "保温杯", "双肩包"]
    return {
        "product_id": product_id,
        "name": rng.choice(names),
        "price": rng.randint(59, 499),
        "stock": rng.randint(0, 120),
        "specs": rng.choice(["标准版", "升级版", "限定色"]),
    }


@tool(args_schema=QueryLogisticsInput)
def query_logistics(order_id: str) -> dict:
    """查询订单对应的物流状态、承运商、运单号和轨迹。用户问物流到哪了时使用。"""
    rng = _rng("logistics", order_id)
    carriers = ["顺丰速运", "中通快递", "圆通速递"]
    cities = ["杭州", "上海", "苏州", "南京"]
    city = rng.choice(cities)
    base = _BASE_TIME + timedelta(hours=rng.randint(1, 12))
    events = [
        {"time": (base - timedelta(hours=8)).strftime("%Y-%m-%d %H:%M"), "event": "商家已发货"},
        {"time": (base - timedelta(hours=4)).strftime("%Y-%m-%d %H:%M"), "event": "快件已到达转运中心"},
        {"time": base.strftime("%Y-%m-%d %H:%M"), "event": f"快件正在派送，当前位置：{city}"},
    ]
    return {
        "order_id": order_id,
        "carrier": rng.choice(carriers),
        "tracking_no": f"SF{rng.randint(10**11, 10**12 - 1)}",
        "status": "运输中",
        "latest_event": events[-1]["event"],
        "events": events,
    }
