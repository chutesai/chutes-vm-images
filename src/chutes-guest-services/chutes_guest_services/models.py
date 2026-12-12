from typing import Optional

from pydantic import BaseModel, Field


class MemoryInfo(BaseModel):
    total: int = Field(..., description="Total memory in bytes")
    used: int = Field(..., description="Used memory in bytes")
    free: int = Field(..., description="Free memory in bytes")


class UtilizationInfo(BaseModel):
    gpu: int = Field(..., description="GPU utilization percentage")
    memory: int = Field(..., description="Memory utilization percentage")


class DeviceInfo(BaseModel):
    uuid: str = Field(..., description="Unique GPU identifier")
    name: str = Field(
        ..., description="Full GPU product name, e.g., 'NVIDIA RTX A6000'"
    )
    memory: int = Field(..., description="")
    # Compute-capability major/minor are absent on some devices/queries; default to None so a caller
    # need not supply them.
    major: Optional[int] = Field(None, description="")
    minor: Optional[int] = Field(None, description="")
    clock_rate: float = Field(..., description="")
    ecc: Optional[bool] = Field(..., description="")
    model_short_ref: str = Field(..., description="Short name for the GPU model")


class GPU(BaseModel):
    device_info: DeviceInfo = Field(..., description="Detailed GPU information")
    model_short_ref: str = Field(
        ..., description="Short reference for GPU model, e.g., 'a6000'"
    )
