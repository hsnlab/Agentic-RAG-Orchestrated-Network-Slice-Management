import simpy
import simpy.rt
import random
import threading
import ipaddress
from scapy.all import IP, TCP, UDP
from scapy.utils import PcapWriter


PROTOCOLS = ["UDP", "TCP", "QUIC", "HTTP3"]
PROTOCOL_WEIGHTS = [0.3, 0.3, 0.3, 0.1]

speed_multiplier = 1.0
running = True


def random_ip():
    return str(ipaddress.IPv4Address(random.randint(0x0B000000, 0xDF000000)))


# ---- PCAP ----
pcap_writer = PcapWriter("flows.pcap", append=True, sync=True)


class Flow:
    def __init__(self, fid, time):
        self.id = fid
        self.timestamp = time

        self.src_ip = random_ip()
        self.dst_ip = random_ip()

        self.protocol = random.choices(PROTOCOLS, PROTOCOL_WEIGHTS)[0]

        self.duration = random.uniform(1, 120)
        self.bytes_per_sec = random.uniform(1e4, 5e6)
        self.packets_per_sec = random.uniform(10, 1000)

        self.flow_iat_mean = random.uniform(1, 100)
        self.flow_iat_std = random.uniform(0.1, 50)

    def __repr__(self):
        return (
            f"[{self.timestamp:6.2f}s] Flow {self.id:03d}\n"
            f"  {self.src_ip} → {self.dst_ip} | {self.protocol}\n"
            f"  Duration: {self.duration:.2f}s\n"
            f"  Rate: {self.bytes_per_sec/1e6:.2f} MB/s | {self.packets_per_sec:.1f} pkt/s\n"
            f"  IAT: mean={self.flow_iat_mean:.2f}ms std={self.flow_iat_std:.2f}\n"
        )

    def to_packet(self):
        ip = IP(src=self.src_ip, dst=self.dst_ip)

        # packet méret közelítés
        size = int(self.bytes_per_sec / self.packets_per_sec)
        size = max(60, min(size, 1500))

        payload = b"X" * size

        # ---- PROTOCOL MAPPING ----
        if self.protocol == "TCP":
            pkt = ip / TCP(
                sport=random.randint(1024, 65535),
                dport=random.choice([80, 443])
            ) / payload

        elif self.protocol == "UDP":
            pkt = ip / UDP(
                sport=random.randint(1024, 65535),
                dport=random.choice([53, 123, 5000])
            ) / payload

        elif self.protocol == "QUIC":
            pkt = ip / UDP(
                sport=random.randint(1024, 65535),
                dport=443  # QUIC tipikusan 443
            ) / payload

        elif self.protocol == "HTTP3":
            pkt = ip / UDP(
                sport=random.randint(1024, 65535),
                dport=443
            ) / payload

        pkt.time = self.timestamp
        return pkt


def flow_generator(env, rate_per_sec=2):
    global speed_multiplier, running

    fid = 0
    base_interval = 1.0 / rate_per_sec

    while running:
        flow = Flow(fid, env.now)

        print(flow)

        pkt = flow.to_packet()
        pcap_writer.write(pkt)

        fid += 1

        adjusted_interval = base_interval / speed_multiplier
        yield env.timeout(adjusted_interval)


def control():
    global speed_multiplier, running

    while running:
        cmd = input()

        if cmd == "+":
            speed_multiplier *= 2
            print(f" Speed: {speed_multiplier}x")

        elif cmd == "-":
            speed_multiplier /= 2
            print(f" Speed: {speed_multiplier}x")

        elif cmd == "q":
            running = False
            print(" Stopping simulation...")


env = simpy.rt.RealtimeEnvironment(factor=1.0)

threading.Thread(target=control, daemon=True).start()

env.process(flow_generator(env, rate_per_sec=2))

env.run()

pcap_writer.close()

print("Saved to flows.pcap")