from typing import Literal

from pydantic import BaseModel, Field


class QueryOrderInput(BaseModel):
    order_id: str = Field(min_length=1, max_length=64, description="订单号，例如 1001")


class QueryProductInput(BaseModel):
    product_id: str = Field(min_length=1, max_length=64, description="商品 ID，例如 P200")


class QueryLogisticsInput(BaseModel):
    order_id: str = Field(min_length=1, max_length=64, description="要查询物流的订单号")


class QueryFAQInput(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=128,
        description="用户的问题，用原话描述即可",
    )
    limit: int = Field(default=3, ge=1, le=5, description="最多返回条数")


class CreateTicketInput(BaseModel):
    description: str = Field(min_length=1, max_length=2000, description="要转人工的问题描述")
    ticket_type: Literal["售后", "投诉", "咨询"] = Field(
        description="工单类型：售后、投诉、咨询"
    )
