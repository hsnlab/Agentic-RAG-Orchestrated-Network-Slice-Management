
import simpy
import simpy.rt
import random
import threading
import ipaddress
from scapy.all import IP, TCP, UDP
from scapy.utils import PcapWriter


# =========================
# UTILS
# =========================
PROTOCOLS = ["UDP", "TCP", "QUIC", "HTTP3"]
PROTOCOL_WEIGHTS = [0.3, 0.3, 0.3, 0.1]
def random_ip():
    return str(ipaddress.IPv4Address(random.randint(0x0B000000, 0xDF000000)))


# =========================
# MODEL
# =========================
class Flow:
    def __init__(
        self,
        fid: int,
        timestamp: float,
        src_ip: str,
        dst_ip: str,
        protocol: str,
        duration: float,
        bytes_per_sec: float,
        packets_per_sec: float,
        flow_iat_mean: float,
        flow_iat_std: float,
    ):
        self.id = fid
        self.timestamp = timestamp
        self.src_ip = src_ip
        self.dst_ip = dst_ip
        self.protocol = protocol
        self.duration = duration
        self.bytes_per_sec = bytes_per_sec
        self.packets_per_sec = packets_per_sec
        self.flow_iat_mean = flow_iat_mean
        self.flow_iat_std = flow_iat_std

    def __repr__(self):
        return (
            f"[{self.timestamp:6.2f}s] Flow {self.id:03d} | "
            f"{self.src_ip} → {self.dst_ip} | {self.protocol}"
        )


# =========================
# GENERATOR
# =========================
class RandomFlowGenerator:
    def generate(self, fid: int, time: float) -> Flow:
        return Flow(
            fid=fid,
            timestamp=time,
            src_ip=random_ip(),
            dst_ip=random_ip(),
            protocol=random.choices(PROTOCOLS, PROTOCOL_WEIGHTS)[0],
            duration=random.uniform(1, 120),
            bytes_per_sec=random.uniform(1e4, 5e6),
            packets_per_sec=random.uniform(10, 1000),
            flow_iat_mean=random.uniform(1, 100),
            flow_iat_std=random.uniform(0.1, 50),
        )


# =========================
# TRANSFORMER
# =========================
class PacketBuilder:
    @staticmethod
    def build(flow: Flow):
        ip = IP(src=flow.src_ip, dst=flow.dst_ip)

        size = int(flow.bytes_per_sec / flow.packets_per_sec)
        size = max(60, min(size, 1500))
        payload = b"X" * size

        if flow.protocol == "TCP":
            pkt = ip / TCP(
                sport=random.randint(1024, 65535),
                dport=random.choice([80, 443])
            ) / payload

        elif flow.protocol == "UDP":
            pkt = ip / UDP(
                sport=random.randint(1024, 65535),
                dport=random.choice([53, 123, 5000])
            ) / payload

        else:  # QUIC, HTTP3 → UDP 443
            pkt = ip / UDP(
                sport=random.randint(1024, 65535),
                dport=443
            ) / payload

        pkt.time = flow.timestamp
        return pkt


# =========================
# STATE (ENGINE CONTROL)
# =========================
class SimulationState:
    def __init__(self):
        self.running = True
        self.speed_multiplier = 1.0


# =========================
# OUTPUT
# =========================
class PcapOutput:
    def __init__(self, filename="flows.pcap"):
        self.writer = PcapWriter(filename, append=False, sync=True)

    def write(self, packet):
        self.writer.write(packet)

    def close(self):
        self.writer.close()


# =========================
# ENGINE (SimPy process)
# =========================
def flow_process(env, generator, output, state, rate_per_sec=2):
    fid = 0
    base_interval = 1.0 / rate_per_sec

    while state.running:
        flow = generator.generate(fid, env.now)

        print(flow)

        pkt = PacketBuilder.build(flow)
        output.write(pkt)

        fid += 1

        adjusted_interval = base_interval / state.speed_multiplier
        yield env.timeout(adjusted_interval)


# =========================
# CONTROL THREAD
# =========================
def control(state: SimulationState):
    while state.running:
        cmd = input()

        if cmd == "+":
            state.speed_multiplier *= 2
            print(f" Speed: {state.speed_multiplier}x")

        elif cmd == "-":
            state.speed_multiplier /= 2
            print(f" Speed: {state.speed_multiplier}x")

        elif cmd == "q":
            state.running = False
            print(" Stopping simulation...")


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    env = simpy.rt.RealtimeEnvironment(factor=1.0)

    state = SimulationState()
    generator = RandomFlowGenerator()
    output = PcapOutput()

    threading.Thread(target=control, args=(state,), daemon=True).start()

    env.process(flow_process(env, generator, output, state, rate_per_sec=2))

    env.run()

    output.close()

    print("Saved to flows.pcap")