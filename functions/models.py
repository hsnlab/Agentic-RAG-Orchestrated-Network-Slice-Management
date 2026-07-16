from typing import List, Literal, Union
from pydantic import BaseModel, Field

class EmbbBody(BaseModel):
    sliceId: str
    site: str
    expDataRateUL: float = Field(ge=0, le=100000)
    expDataRateDL: float = Field(ge=0, le=100000)
    areaTrafficCapUL: float = Field(ge=0, le=100000)
    areaTrafficCapDL: float = Field(ge=0, le=100000)
    userDensity: float = Field(ge=0, le=100000)
    userSpeed: float = Field(ge=0, le=500)
    trafficType: List[str]
    imsi: List[str]

class EmbbRequest(BaseModel):
    endpoint: Literal["/api/v1/sliceInventory/SB/reportSliceParameters/embb"]
    method: Literal["POST"]
    body: EmbbBody

class UrllcBody(BaseModel):
    sliceId: str
    site: str
    latency: float = Field(ge=0.1, le=10)
    jitter: float = Field(ge=0.1, le=2)
    expDataRateUL: float = Field(ge=0, le=100000)
    expDataRateDL: float = Field(ge=0, le=100000)
    trafficType: List[str]
    imsi: List[str]

class UrllcRequest(BaseModel):
    endpoint: Literal["/api/v1/sliceInventory/SB/reportSliceParameters/urllc"]
    method: Literal["POST"]
    body: UrllcBody