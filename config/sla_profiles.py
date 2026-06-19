SLA_PROFILES = {

    "URLLC": {

        "packet_size": (60, 200),
        "packets_per_sec": (200, 500,100),
        "protocols": ["UDP", "QUIC"],
        "src_ip_range": ("10.0.0.", 1, 100),
        "dst_ip_range": ("10.0.1.", 1, 100)
    },

    "eMBB": {

        "packet_size": (800, 1500),
        "packets_per_sec": (100, 300,50),
        "protocols": ["TCP", "QUIC", "HTTP"],
        "src_ip_range": ("10.0.0.", 1, 100),
        "dst_ip_range": ("10.0.1.", 1, 100)
    },

    "mMTC": {

        "packet_size": (50, 150),
        "packets_per_sec": (50, 100, 20),
        "protocols": ["UDP"],
        "src_ip_range": ("10.0.0.", 1, 100),
        "dst_ip_range": ("10.0.1.", 1, 100)
    }

}