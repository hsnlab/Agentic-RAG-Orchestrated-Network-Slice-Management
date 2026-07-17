from llm_test import generate_slice
from slice_api import SliceAPI


api = SliceAPI()


def create_network_slice(user_query):

    request_json = generate_slice(user_query)

    result = api.create_slice(request_json)

    return result