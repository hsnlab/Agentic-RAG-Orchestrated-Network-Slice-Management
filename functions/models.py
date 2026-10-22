from typing import List, Literal, Union
from pydantic import BaseModel, Field


class EmbbBody(BaseModel):
    sliceId: str
    sst_value: int = 1
    userLatency: float = Field(ge=0, le=4)
    controlPlaneLatency: float = Field(ge=0, le=20)
    peakDataRateUL: float = Field(ge=0, le=10)
    peakDataRateDL: float = Field(ge=0, le=20)
    userDataRateUL: float = Field(ge=0, le=50)
    userDataRateDL: float = Field(ge=0, le=100)
    areaTrafficCap: float = Field(ge=0, le=10)
    Mobility: float = Field(ge=0, le=500)




class EmbbRequest(BaseModel):
    endpoint: Literal["/api/v1/sliceInventory/SB/reportSliceParameters/embb"]
    method: Literal["POST"]
    body: EmbbBody

class UrllcBody(BaseModel):
    sliceId: str
    sst_value: int = 2
    userLatency: float = Field(ge=0.1, le=1)
    controlPlaneLatency: float = Field(ge=0, le=20)
    Reliability: float = Field(ge=99.999, le=100)
    Mobility: float = Field(ge=0, le=500)

class UrllcRequest(BaseModel):
    endpoint: Literal["/api/v1/sliceInventory/SB/reportSliceParameters/urllc"]
    method: Literal["POST"]
    body: UrllcBody