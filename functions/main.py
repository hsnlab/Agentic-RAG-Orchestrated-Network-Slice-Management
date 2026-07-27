from skill import create_network_slice

user_query = "Create an eMBB slice for streaming, where traffic type is the transport protocol."
create_network_slice(user_query, json_file_path="predictions.json")