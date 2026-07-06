MODELS = {
    "1": {
        "name": "BAAI/bge-base-en-v1.5",
        "collection": "bge_base"
    },
    "2": {
        "name": "BAAI/bge-small-en-v1.5",
        "collection": "bge_small"
    },
    "3": {
        "name": "sentence-transformers/all-mpnet-base-v2",
        "collection": "mpnet"
    },
    "4": {
        "name": "intfloat/e5-base-v2",
        "collection": "e5_base"
    }
}


def choose_model():

    print("\nAvailable embedding models:\n")

    for key, model in MODELS.items():
        print(f"{key} - {model['name']}")

    choice = input("\nChoose model: ")

    return MODELS.get(choice, MODELS["1"])