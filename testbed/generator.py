import csv
import json
import math
import os
import random
import subprocess
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

NUM_IOT_NODES = 20

SIMULATION_TIME = 36.0

FLOW_ARRIVAL_RATE = 5.0

MAX_FLOWS = 0

UDP_PORT = 9999
TCP_PORT = 9998

SERVER_IP = "10.245.11.83"

OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)

FLOW_CSV = OUTPUT_DIR / "iot_generated_flows.csv"
RESULTS_DIR = OUTPUT_DIR / "iperf_results"
RESULTS_DIR.mkdir(exist_ok=True)


# ============================================================
# TRAFFIC PROFILES
# ============================================================

PROFILES = {

    "PERIODIC_SENSOR": {
        "probability": 0.20,
        "packet_size": (40, 180),
        "rate_kbps": (5, 80),
        "on_time": (0.02, 0.20),
        "off_time": (2.0, 30.0),
        "duration": (2.0, 10.0),
        "tcp_probability": 0.20,
        "slice": "mMTC",
    },

    "TELEMETRY": {
        "probability": 0.10,
        "packet_size": (100, 600),
        "rate_kbps": (50, 1000),
        "on_time": (0.05, 1.0),
        "off_time": (0.5, 10.0),
        "duration": (2.0, 20.0),
        "tcp_probability": 0.50,
        "slice": "mMTC",
    },

    "FAST_SENSOR": {
        "probability": 0.10,
        "packet_size": (64, 300),
        "rate_kbps": (100, 2000),
        "on_time": (0.02, 0.20),
        "off_time": (0.02, 1.0),
        "duration": (1.0, 15.0),
        "tcp_probability": 0.35,
        "slice": "mMTC",
    },

    "INDUSTRIAL_CONTROL": {
        "probability": 0.12,
        "packet_size": (32, 128),
        "period": (0.005, 0.050),
        "on_time": (0.005, 0.020),
        "duration": (1.0, 8.0),
        "tcp_probability": 0.30,
        "slice": "URLLC",
    },

    "INDUSTRIAL_ALARM": {
        "probability": 0.08,
        "packet_size": (32, 256),
        "rate_kbps": (32, 500),
        "on_time": (0.005, 0.050),
        "off_time": (2.0, 20.0),
        "duration": (0.5, 4.0),
        "tcp_probability": 0.10,
        "slice": "URLLC",
    },

    "CAMERA": {
        "probability": 0.12,
        "packet_size": (700, 1400),
        "rate_mbps": (2, 15),
        "on_time": (1.0, 10.0),
        "off_time": (0.05, 1.0),
        "duration": (10.0, 120.0),
        "tcp_probability": 0.55,
        "slice": "eMBB",
    },

    "SURVEILLANCE": {
        "probability": 0.08,
        "packet_size": (800, 1450),
        "rate_mbps": (3, 20),
        "on_time": (2.0, 15.0),
        "off_time": (0.01, 0.5),
        "duration": (20.0, 180.0),
        "tcp_probability": 0.50,
        "slice": "eMBB",
    },

    "BURST": {
        "probability": 0.20,
        "packet_size": (200, 1200),
        "rate_mbps": (1, 5),
        "on_time": (0.05, 1.0),
        "off_time": (1.0, 20.0),
        "duration": (1.0, 15.0),
        "tcp_probability": 0.50,
    },
}


# ============================================================
# FLOW OBJECT
# ============================================================

@dataclass
class Flow:

    generated_flow_id: int

    iot_node: int

    protocol: str

    profile: str

    slice_label: str

    packet_size_bytes: int

    data_rate_bps: int

    on_mean_s: float

    off_mean_s: float

    duration_s: float

    start_s: float

    source_port: int

    destination_port: int


# ============================================================
# RANDOM HELPERS
# ============================================================

def uniform(a, b):
    return random.uniform(a, b)


def choose_profile():

    names = list(PROFILES.keys())

    probabilities = [
        PROFILES[name]["probability"]
        for name in names
    ]

    return random.choices(
        names,
        weights=probabilities,
        k=1
    )[0]


def exponential_interarrival():

    return random.expovariate(FLOW_ARRIVAL_RATE)


def choose_protocol(profile):

    tcp_probability = PROFILES[profile]["tcp_probability"]

    if random.random() < tcp_probability:
        return "TCP"

    return "UDP"


# ============================================================
# PARAMETER GENERATION
# ============================================================

def generate_flow(flow_id, start_time):

    profile = choose_profile()

    config = PROFILES[profile]

    packet_size = random.randint(
        config["packet_size"][0],
        config["packet_size"][1]
    )

    # --------------------------------------------------------
    # DATA RATE
    # --------------------------------------------------------

    if profile == "INDUSTRIAL_CONTROL":

        period = uniform(
            config["period"][0],
            config["period"][1]
        )

        # bits / second
        calculated_rate = (
            packet_size * 8 / period
        )

        data_rate = calculated_rate * uniform(
            0.8,
            1.2
        )

        on_time = uniform(
            config["on_time"][0],
            config["on_time"][1]
        )

        off_time = max(
            0.001,
            period - on_time
        )

    elif "rate_kbps" in config:

        data_rate = random.uniform(
            config["rate_kbps"][0],
            config["rate_kbps"][1]
        ) * 1000

        on_time = uniform(
            config["on_time"][0],
            config["on_time"][1]
        )

        off_time = uniform(
            config["off_time"][0],
            config["off_time"][1]
        )

    else:

        data_rate = random.uniform(
            config["rate_mbps"][0],
            config["rate_mbps"][1]
        ) * 1_000_000

        on_time = uniform(
            config["on_time"][0],
            config["on_time"][1]
        )

        off_time = uniform(
            config["off_time"][0],
            config["off_time"][1]
        )

    # --------------------------------------------------------
    # BURST SLICE
    # --------------------------------------------------------

    if profile == "BURST":

        slice_label = (
            "eMBB"
            if data_rate >= 3_000_000
            else "mMTC"
        )

    else:

        slice_label = config["slice"]

    # --------------------------------------------------------
    # DURATION
    # --------------------------------------------------------

    duration = uniform(
        config["duration"][0],
        config["duration"][1]
    )

    protocol = choose_protocol(profile)

    if protocol == "UDP":
        destination_port = UDP_PORT
    else:
        destination_port = TCP_PORT

    source_port = random.randint(
        10000,
        60000
    )

    iot_node = random.randrange(
        NUM_IOT_NODES
    )

    return Flow(
        generated_flow_id=flow_id,
        iot_node=iot_node,
        protocol=protocol,
        profile=profile,
        slice_label=slice_label,
        packet_size_bytes=packet_size,
        data_rate_bps=int(data_rate),
        on_mean_s=on_time,
        off_mean_s=off_time,
        duration_s=duration,
        start_s=start_time,
        source_port=source_port,
        destination_port=destination_port,
    )


# ============================================================
# CSV LOGGER
# ============================================================

csv_lock = threading.Lock()

csv_file = open(
    FLOW_CSV,
    "w",
    newline=""
)

csv_writer = csv.DictWriter(
    csv_file,
    fieldnames=[
        "generated_flow_id",
        "iot_node",
        "protocol",
        "profile",
        "slice_label",
        "packet_size_bytes",
        "data_rate_bps",
        "on_mean_s",
        "off_mean_s",
        "duration_s",
        "start_s",
        "source_port",
        "destination_port",
    ]
)

csv_writer.writeheader()


# ============================================================
# IPERF EXECUTION
# ============================================================

def run_flow(flow):

    container = f"iot-client-{flow.iot_node}"

    result_file = (
        RESULTS_DIR /
        f"flow_{flow.generated_flow_id}.json"
    )

    command = [
        "docker",
        "exec",
        container,
        "iperf3",
        "-c",
        SERVER_IP,
        "-p",
        str(flow.destination_port),
        "-t",
        str(math.ceil(flow.duration_s)),
        "-l",
        str(flow.packet_size_bytes),
        "-J",
    ]

    # --------------------------------------------------------
    # UDP
    # --------------------------------------------------------

    if flow.protocol == "UDP":

        command.extend([
            "-u",
            "-b",
            str(flow.data_rate_bps),
        ])

    # --------------------------------------------------------
    # TCP
    # --------------------------------------------------------

    else:

        # iperf3 TCP naturally attempts to use
        # the available bandwidth.
        #
        # -b can be used for controlled pacing.
        command.extend([
            "-b",
            str(flow.data_rate_bps),
        ])

    start = time.time()

    try:

        process = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=flow.duration_s + 30
        )

        elapsed = time.time() - start

        result = {
            "flow": asdict(flow),
            "execution": {
                "return_code": process.returncode,
                "elapsed_s": elapsed,
                "stdout": process.stdout,
                "stderr": process.stderr,
            }
        }

        with open(result_file, "w") as f:
            json.dump(
                result,
                f,
                indent=2
            )

    except Exception as e:

        result = {
            "flow": asdict(flow),
            "execution": {
                "error": str(e)
            }
        }

        with open(result_file, "w") as f:
            json.dump(
                result,
                f,
                indent=2
            )


# ============================================================
# FLOW SCHEDULER
# ============================================================

def scheduler():

    flow_id = 0

    experiment_start = time.monotonic()

    next_flow_time = experiment_start

    while True:

        elapsed = (
            time.monotonic()
            - experiment_start
        )

        if elapsed >= SIMULATION_TIME:
            break

        if MAX_FLOWS > 0 and flow_id >= MAX_FLOWS:
            break

        # ----------------------------------------------------
        # Generate next flow
        # ----------------------------------------------------

        interarrival = exponential_interarrival()

        next_flow_time += interarrival

        sleep_time = (
            next_flow_time
            - time.monotonic()
        )

        if sleep_time > 0:
            time.sleep(sleep_time)

        elapsed = (
            time.monotonic()
            - experiment_start
        )

        if elapsed >= SIMULATION_TIME:
            break

        flow = generate_flow(
            flow_id,
            elapsed
        )

        # ----------------------------------------------------
        # Log metadata
        # ----------------------------------------------------

        with csv_lock:

            csv_writer.writerow(
                asdict(flow)
            )

            csv_file.flush()

        print(
            f"[{elapsed:8.3f}s] "
            f"FLOW {flow.generated_flow_id:6d} "
            f"node={flow.iot_node:2d} "
            f"{flow.profile:20s} "
            f"{flow.protocol:3s} "
            f"{flow.data_rate_bps / 1e6:.3f} Mbps "
            f"{flow.packet_size_bytes} B "
            f"{flow.duration_s:.2f}s "
            f"slice={flow.slice_label}"
        )

        # ----------------------------------------------------
        # Execute asynchronously
        # ----------------------------------------------------

        thread = threading.Thread(
            target=run_flow,
            args=(flow,),
            daemon=True
        )

        thread.start()

        flow_id += 1

    print()
    print("Flow generation finished.")
    print(f"Generated flows: {flow_id}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("Starting IoT traffic generator")
    print(f"Nodes:          {NUM_IOT_NODES}")
    print(f"Duration:       {SIMULATION_TIME}s")
    print(f"Flow rate:      {FLOW_ARRIVAL_RATE} flows/s")
    print(f"Server:         {SERVER_IP}")
    print()

    try:
        scheduler()

    finally:
        csv_file.close()