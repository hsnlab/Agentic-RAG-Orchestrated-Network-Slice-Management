from typing import Literal
from pydantic import BaseModel, Field


class SliceUEAttachRequest(BaseModel):

    imsi: Literal[
        "202031001004122",
        "202031001004123"
    ]

    sliceId: Literal[
        "slice1",
        "slice2"
    ]

    usedDataRateUL: int = Field(
        ge=1,
        le=10000
    )

    usedDataRateDL: int = Field(
        ge=1,
        le=20000
    )
