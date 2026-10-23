from enum import Enum

from pydantic import BaseModel, Field


class IssueType(str, Enum):
    refund = "refund"
    return_refund = "return_refund"
    exchange = "exchange"
    reshipment = "reshipment"
    repair = "repair"
    logistics_issue = "logistics_issue"
    other = "other"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9_-]{1,64}$",
    )


class AfterSalesRequest(BaseModel):
    text: str = Field(min_length=1, max_length=8000)


class AfterSalesInfo(BaseModel):
    order_id: str | None = Field(
        default=None,
        description="用户明确提供的订单号；未提供则为 null，禁止猜测",
    )
    issue_type: IssueType = Field(
        description="售后诉求类型；无法判断时选择 other",
    )
    expected_resolution: str | None = Field(
        default=None,
        description="用户期望的解决方式；未明确则为 null",
    )
