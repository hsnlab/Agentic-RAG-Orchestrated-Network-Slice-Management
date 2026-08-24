from typing import List, Literal, Union
from pydantic import BaseModel, Field

SiteType = Literal["antwerp", "Antwerp"]

class EmbbBody(BaseModel):
    sliceId: str
    site: SiteType = "antwerp"
    expDataRateUL: float = Field(ge=100, le=10000)
    expDataRateDL: float = Field(ge=100, le=10000)
    areaTrafficCapUL: float = Field(ge=150, le=10000)
    areaTrafficCapDL: float = Field(ge=150, le=10000)
    userDensity: float = Field(ge=1, le=10000)
    userSpeed: float = Field(ge=1, le=500)
    trafficType: List[str]
    imsi: List[int]

class EmbbRequest(BaseModel):
    endpoint: Literal["/api/v1/sliceInventory/SB/reportSliceParameters/embb"]
    method: Literal["POST"]
    body: EmbbBody

class UrllcBody(BaseModel):
    sliceId: str
    site: SiteType = "antwerp"
    latency: float = Field(ge=0.1, le=10)
    jitter: float = Field(ge=0.01, le=1)
    expDataRateUL: float = Field(ge=1, le=10000)
    expDataRateDL: float = Field(ge=1, le=10000)
    trafficType: List[str]
    imsi: List[int]

class UrllcRequest(BaseModel):
    endpoint: Literal["/api/v1/sliceInventory/SB/reportSliceParameters/urllc"]
    method: Literal["POST"]
    body: UrllcBody