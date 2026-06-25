from fastapi import FastAPI
import threading
import uvicorn

app = FastAPI()

# Megosztott állapot a szálak között
shared_state = {
    "pending_config": None,
    "lock": threading.Lock()
}

@app.post("/update_config")
async def update_config(robot: str, scenario: str):
    with shared_state["lock"]:
        shared_state["pending_config"] = {"robot": robot, "scenario": scenario}
    return {"status": "success", "message": f"Queued {robot} - {scenario}"}

def run_api():
    uvicorn.run(app, host="0.0.0.0", port=8000)