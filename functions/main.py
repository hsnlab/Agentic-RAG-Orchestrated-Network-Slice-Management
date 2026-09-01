from skill import create_network_slice


user_query = """
Attach the UE to the slice.

Determine the appropriate usedDataRateUL and usedDataRateDL
from the traffic prediction and retrieved knowledge.
"""

imsi = "TercofinII"
slice_id = "AntwerpEmbb01"

create_network_slice(
    user_query=user_query,
    imsi=imsi,
    slice_id=slice_id
)
