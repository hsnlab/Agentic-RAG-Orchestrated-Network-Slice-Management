from pydantic import BaseModel, Field


class SliceUEAttachRequest(BaseModel):
    imsi: str
    sliceId: str
    usedDataRateUL: int = Field(ge=0, le=10000)
    usedDataRateDL: int = Field(ge=0, le=20000)
