def make_decision(features, retrieved_docs):

    overload_count = 0

    for doc in retrieved_docs:

        if "Operational state: overloaded" in doc:
            overload_count += 1

    load = features["load_ratio"]

    if load > 1.2 and overload_count >= 3:

        return {
            "action": "increase_bandwidth",
            "value": 30,
            "confidence": "high"
        }

    if load > 1.2:

        return {
            "action": "increase_bandwidth",
            "value": 15,
            "confidence": "medium"
        }

    return {
        "action": "keep_current",
        "confidence": "high"
    }