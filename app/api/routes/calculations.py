from datetime import UTC, datetime
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import authorize, get_session, require_api_key
from app.core.telemetry import CALCULATIONS
from app.db.models import AuditEvent, Calculation, CalculationInput, CalculationResult
from app.domain.calculations import (
    DepreciationInput,
    DepreciationResult,
    UtilityAllocationInput,
    UtilityAllocationResult,
    calculate_linear_depreciation,
    calculate_utility_allocation,
)

router = APIRouter(prefix="/api/v1/calculations", dependencies=[Depends(require_api_key)])


@router.post(
    "/depreciation", response_model=DepreciationResult, summary="Calculate linear depreciation"
)
async def depreciation(data: DepreciationInput, request: Request,
                       session: AsyncSession = Depends(get_session)) -> DepreciationResult:
    tenant_id = await authorize(request, session, None, "calculate")
    CALCULATIONS.labels(kind="depreciation").inc()
    result = calculate_linear_depreciation(data)
    await persist(session, tenant_id, "depreciation", data, result,
                  "(acquisition_cost - residual_value) / useful_life_months * applicable_months",
                  data.rounding_mode, "amount_for_period")
    return result


@router.post(
    "/utility-allocation",
    response_model=UtilityAllocationResult,
    summary="Allocate utility cost over overlapping periods",
)
async def utility_allocation(data: UtilityAllocationInput, request: Request,
                             session: AsyncSession = Depends(get_session)) -> UtilityAllocationResult:
    tenant_id = await authorize(request, session, None, "calculate")
    CALCULATIONS.labels(kind="utility_allocation").inc()
    result = calculate_utility_allocation(data)
    await persist(session, tenant_id, "utility_allocation", data, result,
                  "total_amount * overlapping_days / billing_days * area_ratio * occupancy_ratio",
                  "ROUND_HALF_UP", "allocated_amount")
    return result


async def persist(session: AsyncSession, tenant_id: UUID, kind: str, data: BaseModel,
                  result: DepreciationResult | UtilityAllocationResult, formula: str, rounding: str, value_field: str) -> None:
    record = Calculation(tenant_id=tenant_id, kind=kind, formula=formula,
                         intermediate_steps=result.steps, rounding_rule=rounding)
    session.add(record)
    await session.flush()
    for name, value in data.model_dump(mode="json").items():
        session.add(CalculationInput(tenant_id=tenant_id, calculation_id=record.id,
                                    name=name, value=str(value)))
    session.add(CalculationResult(tenant_id=tenant_id, calculation_id=record.id,
        value=getattr(result, value_field), output=result.model_dump(mode="json")))
    session.add(AuditEvent(timestamp=datetime.now(UTC), tenant_id=tenant_id, event_type="calculation_created", entity_type="calculation",
        entity_id=str(record.id), correlation_id=str(uuid4()), metadata_json={"kind": kind}))
    await session.commit()


@router.get("", summary="List persisted tenant calculations")
async def history(request: Request, session: AsyncSession = Depends(get_session)) -> list[dict[str, object]]:
    tenant_id = await authorize(request, session, None, "read")
    rows = (await session.execute(select(Calculation, CalculationResult).join(CalculationResult,
        CalculationResult.calculation_id == Calculation.id).where(Calculation.tenant_id == tenant_id)
        .order_by(Calculation.created_at.desc()).limit(100))).all()
    return [{"id": str(record.id), "kind": record.kind, "formula": record.formula,
             "rounding_rule": record.rounding_rule, "output": result.output} for record, result in rows]
