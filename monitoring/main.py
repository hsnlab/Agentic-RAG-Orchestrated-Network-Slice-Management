from fastapi import FastAPI
from datetime import datetime, timezone

app = FastAPI(
    title="Network Slice Monitoring API",
    version="1.0.0"
)

# Egyszerű memória-alapú storage indulásnak
services = {
    "ns3": {
        "status": "UNKNOWN",
        "last_update": None
    },
    "gnn": {
        "status": "UNKNOWN",
        "last_update": None
    },
    "rag": {
        "status": "UNKNOWN",
        "last_update": None
    },
    "slice_api": {
        "status": "UNKNOWN",
        "last_update": None
    }
}

predictions = []
events = []


def now():
    return datetime.now(timezone.utc).isoformat()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "timestamp": now()
    }


@app.get("/services")
def get_services():
    return services

@app.post("/services/{service_name}")
def update_service(service_name: str, status_code: int, status: str = "OK"):

    services[service_name] = {
        "status": status,
        "status_code": status_code,
        "last_update": now()
    }

    return services[service_name]


@app.post("/predictions")
def add_prediction(prediction: dict):
    prediction["timestamp"] = now()

    predictions.append(prediction)

    return {
        "status": "stored",
        "prediction": prediction
    }


@app.get("/predictions")
def get_predictions():
    return {
        "count": len(predictions),
        "items": predictions
    }


@app.post("/events")
def add_event(event: dict):
    event["timestamp"] = now()

    events.append(event)

    return {
        "status": "stored",
        "event": event
    }


@app.get("/events")
def get_events():
    return {
        "count": len(events),
        "items": events
    }


@app.get("/metrics")
def metrics():

    total_predictions = len(predictions)

    urlcc = sum(
        1 for p in predictions
        if p.get("recommended_slice") == "URLLC"
    )

    embb = sum(
        1 for p in predictions
        if p.get("recommended_slice") == "eMBB"
    )

    return {
        "timestamp": now(),

        "pipeline": services,

        "predictions": {
            "total": total_predictions,
            "URLLC": urlcc,
            "eMBB": embb
        },

        "events": {
            "total": len(events)
        }
    }