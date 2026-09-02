import csv
import math
import random
import subprocess
import threading
import time
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

NUM_IOT_NODES = 1

# Select traffic type:
#   "URLLC"
#   "eMBB"
TRAFFIC_TYPE = "URLLC"

SIMULATION_TIME = 36.0
FLOW_ARRIVAL_RATE = 5.0
MAX_FLOWS = 0  # 0 = unlimited

SERVER_IP = "10.245.11.83"

TCP_PORT = 9998
UDP_PORT = 9999

OUTPUT_DIR = Path("results")
IPERF_OUTPUT_DIR = OUTPUT_DIR / "iperf_results"
FLOW_METADATA_CSV = OUTPUT_DIR / "iot_generated_flows.csv"

DOCKER_NETWORK_PREFIX = "172.20.0."


# ============================================================
# TRAFFIC PROFILES
# ============================================================

PROFILES = {

    # --------------------------------------------------------
    # URLLC
    # --------------------------------------------------------

    "INDUSTRIAL_CONTROL": {
        "probability": 0.60,
        "packet_size": (32, 128),
        "period": (0.005, 0.050),
        "on": (0.005, 0.020),
        "off": (0.0, 0.0),
        "duration": (1.0, 8.0),
        "tcp_probability": 0.30,
        "slice_label": "URLLC",
    },

    "INDUSTRIAL_ALARM": {
        "probability": 0.40,
        "packet_size": (32, 256),
        "data_rate": (32e3, 500e3),
        "on": (0.005, 0.050),
        "off": (2.0, 20.0),
        "duration": (0.5, 4.0),
        "tcp_probability": 0.10,
        "slice_label": "URLLC",
    },

    # --------------------------------------------------------
    # eMBB
    # --------------------------------------------------------

    "CAMERA": {
        "probability": 0.60,
        "packet_size": (700, 1400),
        "data_rate": (2e6, 15e6),
        "on": (1.0, 10.0),
        "off": (0.05, 1.0),
        "duration": (10.0, 120.0),
        "tcp_probability": 0.55,
        "slice_label": "eMBB",
    },

    "SURVEILLANCE": {
        "probability": 0.40,
        "packet_size": (800, 1450),
        "data_rate": (3e6, 20e6),
        "on": (2.0, 15.0),
        "off": (0.01, 0.5),
        "duration": (20.0, 180.0),
        "tcp_probability": 0.50,
        "slice_label": "eMBB",
    },
}


# ============================================================
# SELECT ACTIVE PROFILES
# ============================================================

if TRAFFIC_TYPE not in ("URLLC", "eMBB"):
    raise ValueError(
        f"Invalid TRAFFIC_TYPE={TRAFFIC_TYPE}. "
        "Use 'URLLC' or 'eMBB'."
    )

ACTIVE_PROFILES = {
    name: profile
    for name, profile in PROFILES.items()
    if profile["slice_label"] == TRAFFIC_TYPE
}

if not ACTIVE_PROFILES:
    raise RuntimeError(
        f"No profiles configured for traffic type {TRAFFIC_TYPE}"
    )

total_probability = sum(
    p["probability"]
    for p in ACTIVE_PROFILES.values()
)

for profile in ACTIVE_PROFILES.values():
    profile["normalized_probability"] = (
        profile["probability"] / total_probability
    )

PROFILE_NAMES = list(ACTIVE_PROFILES.keys())

PROFILE_WEIGHTS = [
    ACTIVE_PROFILES[name]["normalized_probability"]
    for name in PROFILE_NAMES
]


# ============================================================
# HELPERS
# ============================================================

def get_source_ip(iot_node):
    """
    Docker IP mapping:

        iot-client-0 -> 172.20.0.2
        iot-client-1 -> 172.20.0.3
        ...
    """
    return f"{DOCKER_NETWORK_PREFIX}{iot_node + 2}"


def choose_profile():
    return random.choices(
        PROFILE_NAMES,
        weights=PROFILE_WEIGHTS,
        k=1,
    )[0]


# ============================================================
# FLOW GENERATION
# ============================================================

def generate_flow(flow_id):

    profile_name = choose_profile()
    profile = ACTIVE_PROFILES[profile_name]

    packet_size = random.randint(
        profile["packet_size"][0],
        profile["packet_size"][1],
    )

    # --------------------------------------------------------
    # Data rate
    # --------------------------------------------------------

    if "data_rate" in profile:

        data_rate = random.uniform(
            profile["data_rate"][0],
            profile["data_rate"][1],
        )

    else:

        # Industrial control:
        # rate ~= packet_size * 8 / period

        period = random.uniform(
            profile["period"][0],
            profile["period"][1],
        )

        data_rate = (
            packet_size * 8 / period
        )

        data_rate *= random.uniform(
            0.8,
            1.2,
        )

    # --------------------------------------------------------
    # ON/OFF parameters
    # --------------------------------------------------------

    on_mean = random.uniform(
        profile["on"][0],
        profile["on"][1],
    )

    off_mean = random.uniform(
        profile["off"][0],
        profile["off"][1],
    )

    # --------------------------------------------------------
    # Duration
    # --------------------------------------------------------

    duration = random.uniform(
        profile["duration"][0],
        profile["duration"][1],
    )

    # --------------------------------------------------------
    # Protocol
    # --------------------------------------------------------

    if random.random() < profile["tcp_probability"]:
        protocol = "TCP"
        destination_port = TCP_PORT
    else:
        protocol = "UDP"
        destination_port = UDP_PORT

    source_port = random.randint(
        1024,
        65535,
    )

    # One container for now.
    iot_node = 0

    source_ip = get_source_ip(iot_node)

    return {
        "generated_flow_id": flow_id,
        "iot_node": iot_node,
        "src_ip": source_ip,
        "protocol": protocol,
        "profile": profile_name,
        "slice_label": profile["slice_label"],
        "packet_size_bytes": packet_size,
        "data_rate_bps": data_rate,
        "on_mean_s": on_mean,
        "off_mean_s": off_mean,
        "duration_s": duration,
        "source_port": source_port,
        "destination_port": destination_port,
    }


# ============================================================
# RUN IPERF FLOW
# ============================================================

def run_flow(flow):

    flow_id = flow["generated_flow_id"]
    node = flow["iot_node"]

    container = f"iot-client-{node}"

    protocol = flow["protocol"]
    source_ip = flow["src_ip"]

    destination_port = flow["destination_port"]

    duration = max(
        1,
        math.ceil(flow["duration_s"]),
    )

    packet_size = flow["packet_size_bytes"]
    data_rate = flow["data_rate_bps"]

    output_file = (
        IPERF_OUTPUT_DIR
        / f"flow_{flow_id}.json"
    )

    command = [
        "docker",
        "exec",
        container,
        "iperf3",
        "-c",
        SERVER_IP,
        "-p",
        str(destination_port),
        "-t",
        str(duration),
        "-l",
        str(packet_size),
        "-B",
        source_ip,
        "-J",
    ]

    # --------------------------------------------------------
    # UDP
    # --------------------------------------------------------

    if protocol == "UDP":

        command.extend([
            "-u",
            "-b",
            str(int(data_rate)),
        ])

    # --------------------------------------------------------
    # TCP
    # --------------------------------------------------------

    else:

        command.extend([
            "-b",
            str(int(data_rate)),
        ])

    print(
        f"[FLOW {flow_id}] "
        f"{protocol} "
        f"{flow['profile']} "
        f"{source_ip}:{flow['source_port']} -> "
        f"{SERVER_IP}:{destination_port} "
        f"{data_rate / 1e6:.3f} Mbps "
        f"{duration}s"
    )

    start_time = time.time()

    try:

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=duration + 30,
        )

        end_time = time.time()

        # Save iperf JSON.
        try:
            output_file.write_text(
                result.stdout,
                encoding="utf-8",
            )
        except Exception as e:
            print(
                f"[FLOW {flow_id}] "
                f"Could not save iperf result: {e}"
            )

        if result.returncode != 0:

            print(
                f"[FLOW {flow_id}] "
                f"iperf3 failed: "
                f"{result.stderr.strip()}"
            )

        else:

            print(
                f"[FLOW {flow_id}] "
                f"finished in "
                f"{end_time - start_time:.2f}s"
            )

    except subprocess.TimeoutExpired:

        print(
            f"[FLOW {flow_id}] "
            f"iperf3 timeout"
        )

    except Exception as e:

        print(
            f"[FLOW {flow_id}] "
            f"exception: {e}"
        )


# ============================================================
# CSV
# ============================================================

def write_csv_header():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    IPERF_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        FLOW_METADATA_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "generated_flow_id",
                "iot_node",
                "src_ip",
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
            ],
        )

        writer.writeheader()


def append_flow_to_csv(flow, start_s):

    with open(
        FLOW_METADATA_CSV,
        "a",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "generated_flow_id",
                "iot_node",
                "src_ip",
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
            ],
        )

        row = dict(flow)
        row["start_s"] = start_s

        writer.writerow(row)


# ============================================================
# GENERATOR
# ============================================================

def run_generator():

    print("=" * 60)
    print("Traffic Generator")
    print("=" * 60)

    print(f"Traffic type : {TRAFFIC_TYPE}")
    print("Container    : iot-client-0")
    print(f"Server       : {SERVER_IP}")
    print(f"Simulation   : {SIMULATION_TIME}s")
    print(f"Arrival rate : {FLOW_ARRIVAL_RATE} flows/s")

    print(
        f"Profiles     : {', '.join(PROFILE_NAMES)}"
    )

    print("=" * 60)

    write_csv_header()

    start_time = time.time()

    flow_id = 0
    threads = []

    # --------------------------------------------------------
    # Generate flows
    # --------------------------------------------------------

    while True:

        elapsed = time.time() - start_time

        if elapsed >= SIMULATION_TIME:
            break

        if MAX_FLOWS > 0 and flow_id >= MAX_FLOWS:
            break

        interarrival = random.expovariate(
            FLOW_ARRIVAL_RATE
        )

        remaining = (
            SIMULATION_TIME - elapsed
        )

        if interarrival > remaining:
            break

        time.sleep(interarrival)

        elapsed = time.time() - start_time

        if elapsed >= SIMULATION_TIME:
            break

        if MAX_FLOWS > 0 and flow_id >= MAX_FLOWS:
            break

        flow = generate_flow(flow_id)

        append_flow_to_csv(
            flow,
            elapsed,
        )

        thread = threading.Thread(
            target=run_flow,
            args=(flow,),
            daemon=True,
        )

        thread.start()

        threads.append(thread)

        flow_id += 1

    print()
    print(
        f"Generation finished. "
        f"Started {flow_id} flows."
    )

    # --------------------------------------------------------
    # Wait for active flows
    # --------------------------------------------------------

    print("Waiting for active flows...")

    for thread in threads:
        thread.join()

    print()
    print("=" * 60)
    print("Experiment finished")
    print("=" * 60)

    print(f"Generated flows : {flow_id}")
    print(f"Traffic type    : {TRAFFIC_TYPE}")
    print(f"Metadata        : {FLOW_METADATA_CSV}")
    print(f"iperf results   : {IPERF_OUTPUT_DIR}")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    run_generator()