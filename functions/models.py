from typing import List, Literal, Union
from pydantic import BaseModel, Field


class EmbbBody(BaseModel):
    sliceId: str
    sst_value: int = 1
    userLatency: float = Field(ge=0, le=4)
    controlPlaneLatency: int = Field(ge=1, le=20)
    peakDataRateUL: int = Field(ge=10, le=10)
    peakDataRateDL: int = Field(ge=20, le=20)
    userDataRateUL: int = Field(ge=1, le=50)
    userDataRateDL: int = Field(ge=1, le=100)
    areaTrafficCap: int = Field(ge=1, le=10)




class EmbbRequest(BaseModel):
    endpoint: str
    method: Literal["POST"]
    body: EmbbBody

class UrllcBody(BaseModel):
    sliceId: str
    sst_value: int = 2
    userLatency: float = Field(ge=0.1, le=1)
    controlPlaneLatency: int = Field(ge=1, le=20)
    Reliability: float = Field(ge=99.999, le=100)

class UrllcRequest(BaseModel):
    endpoint: str
    method: Literal["POST"]
    body: UrllcBody