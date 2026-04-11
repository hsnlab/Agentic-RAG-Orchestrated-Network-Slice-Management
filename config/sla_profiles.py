SLA_PROFILES = {
    "URLLC": {
        "packet_size": (60, 200),
        "flow_duration": (0.5, 2),
        "flow_bytes_per_sec": (10000, 50000),
        "flow_packets_per_sec": (100, 500),
        "protocols": ["UDP", "QUIC"]
    },
    "eMBB": {
        "packet_size": (800, 1500),
        "flow_duration": (2, 10),
        "flow_bytes_per_sec": (100000, 1000000),
        "flow_packets_per_sec": (50, 300),
        "protocols": ["TCP", "QUIC"]
    },
    "mMTC": {
        "packet_size": (50, 150),
        "flow_duration": (5, 30),
        "flow_bytes_per_sec": (1000, 10000),
        "flow_packets_per_sec": (1, 10),
        "protocols": ["UDP"]
    }
}