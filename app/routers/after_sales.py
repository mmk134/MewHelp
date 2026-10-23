import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.llm import get_structured_model
from app.prompts import render_extraction_prompt
from app.schemas import AfterSalesInfo, AfterSalesRequest

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["after-sales"])


@router.post("/after-sales/extract", response_model=AfterSalesInfo)
async def extract_after_sales(
    payload: AfterSalesRequest,
    structured_model=Depends(get_structured_model),
) -> AfterSalesInfo:
    prompt = render_extraction_prompt(payload.text)
    try:
        result = await structured_model.ainvoke(prompt)
        if not isinstance(result, AfterSalesInfo):
            result = AfterSalesInfo.model_validate(result)
        if result.order_id is not None:
            cleaned_order_id = result.order_id.strip() or None
            result = result.model_copy(
                update={"order_id": cleaned_order_id}
            )
        return result
    except Exception:
        logger.exception("after-sales extraction failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="售后信息提取失败，请稍后重试",
        )
