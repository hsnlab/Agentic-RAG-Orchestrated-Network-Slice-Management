from skill import create_network_slice


user_query = """
Attach the UE to the slice.

Determine the appropriate usedDataRateUL and usedDataRateDL
from the traffic prediction and retrieved knowledge.
"""


create_network_slice(
    user_query=user_query
)
