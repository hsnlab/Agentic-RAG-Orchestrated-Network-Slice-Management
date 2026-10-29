from skill import create_network_slice
from logger import start_logging

log_file = start_logging()

user_query = (
    "Create a network slice based on the input JSON. "
    "Use the slice_classifier's recommended_slice field "
    "to determine whether the slice should be eMBB or URLLC, "
    "and use the predicted parameters from the prediction "
    "section to configure the slice appropriately."
)



create_network_slice(
    user_query,
    use_rag=True,
    benchmark=True
)

create_network_slice(
    user_query,
    use_rag=False,
    benchmark=True
)



