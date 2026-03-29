import simpy
import simpy.rt
import random
import threading

from scapy.all import IP, TCP, UDP, ICMP
from scapy.utils import PcapWriter


# =========================
# CONSTANTS
# =========================
PROTOCOLS = ["UDP", "TCP", "QUIC", "HTTP3", "ICMP"]
PROTOCOL_WEIGHTS = [0.35, 0.25, 0.30, 0.08, 0.02]

QOS_CLASSES = ["URLLC", "eMBB", "mMTC"]
QOS_WEIGHTS = [0.2, 0.5, 0.3]


# =========================
# MODEL
# =========================
class Packet:
    def __init__(
        self,
        pid: int,
        timestamp: float,
        src_ip: str,
        dst_ip: str,
        protocol: str,
        qos: str,
        size: int,
    ):
        self.id = pid
        self.timestamp = timestamp
        self.src_ip = src_ip
        self.dst_ip = dst_ip
        self.protocol = protocol
        self.qos = qos
        self.size = size

    def __repr__(self):
        return (
            f"[{self.timestamp:6.2f}s] "
            f"Packet {self.id:03d} | {self.protocol:5} | {self.qos:5} | {self.size}B"
        )


# =========================
# GENERATOR
# =========================
class RandomPacketGenerator:

    def generate(self, pid: int, time: float) -> Packet:
        protocol = random.choices(PROTOCOLS, PROTOCOL_WEIGHTS)[0]
        qos = random.choices(QOS_CLASSES, QOS_WEIGHTS)[0]

        if random.random() < 0.5:
            src_ip = f"10.0.0.{random.randint(1,100)}"
            dst_ip = f"10.0.1.{random.randint(1,100)}"
        else:
            src_ip = f"10.0.1.{random.randint(1,100)}"
            dst_ip = f"10.0.0.{random.randint(1,100)}"

        
        if qos == "URLLC":
            size = random.randint(60, 200)
        elif qos == "eMBB":
            size = random.randint(500, 1500)
        else:
            size = random.randint(50, 300)

        return Packet(
            pid=pid,
            timestamp=time,
            src_ip=src_ip,
            dst_ip=dst_ip,
            protocol=protocol,
            qos=qos,
            size=size,
        )


# =========================
# TRANSFORMER
# =========================
class PacketBuilder:

    @staticmethod
    def build(packet: Packet):
        ip = IP(src=packet.src_ip, dst=packet.dst_ip)
        payload = b"X" * packet.size

        if packet.protocol == "TCP":
            pkt = ip / TCP(
                sport=random.randint(1024, 65535),
                dport=random.choice([80, 443])
            ) / payload

        elif packet.protocol == "UDP":
            pkt = ip / UDP(
                sport=random.randint(1024, 65535),
                dport=random.choice([53, 123, 5000])
            ) / payload

        elif packet.protocol in ["QUIC", "HTTP3"]:
            pkt = ip / UDP(
                sport=random.randint(1024, 65535),
                dport=443
            ) / payload

        elif packet.protocol == "ICMP":
            pkt = ip / ICMP() / payload

        pkt.time = packet.timestamp
        return pkt


# =========================
# STATE
# =========================
class SimulationState:
    def __init__(self):
        self.running = True
        self.speed_multiplier = 1.0


# =========================
# OUTPUT
# =========================
class PcapOutput:
    def __init__(self, filename="traffic2.pcap"):
        self.writer = PcapWriter(filename, append=False, sync=True)

    def write(self, packet):
        self.writer.write(packet)

    def close(self):
        self.writer.close()


# =========================
# ENGINE
# =========================
def packet_process(env, generator, output, state, rate_per_sec=10):
    pid = 0
    base_interval = 1.0 / rate_per_sec

    while state.running:
        packet = generator.generate(pid, env.now)

        print(packet)

        scapy_pkt = PacketBuilder.build(packet)
        output.write(scapy_pkt)

        pid += 1

        adjusted_interval = base_interval / state.speed_multiplier
        yield env.timeout(adjusted_interval)


# =========================
# CONTROL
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
    generator = RandomPacketGenerator()
    output = PcapOutput()

    threading.Thread(target=control, args=(state,), daemon=True).start()

    env.process(packet_process(env, generator, output, state, rate_per_sec=10))

    env.run()

    output.close()

    print("Saved to traffic2.pcap")