import simpy
import simpy.rt
import random
import threading
from scapy.all import IP, TCP, UDP, ICMP
from scapy.utils import PcapWriter


PROTOCOLS = ["UDP", "TCP", "QUIC", "HTTP3", "ICMP"]
PROTOCOL_WEIGHTS = [0.35, 0.25, 0.30, 0.08, 0.02]

QOS_CLASSES = ["URLLC", "eMBB", "mMTC"]
QOS_WEIGHTS = [0.2, 0.5, 0.3]


speed_multiplier = 1.0
running = True



pcap_writer = PcapWriter("traffic2.pcap", append=True, sync=True)


class Packet:
    def __init__(self, pid, time):
        self.id = pid
        self.timestamp = time

        self.src_ip = f"10.0.0.{random.randint(1,254)}"
        self.dst_ip = f"10.0.1.{random.randint(1,254)}"

        self.protocol = random.choices(PROTOCOLS, PROTOCOL_WEIGHTS)[0]
        self.qos = random.choices(QOS_CLASSES, QOS_WEIGHTS)[0]

        if self.qos == "URLLC":
            self.size = random.randint(60, 200)
        elif self.qos == "eMBB":
            self.size = random.randint(500, 1500)
        else:
            self.size = random.randint(50, 300)

    def __repr__(self):
        return (
            f"[{self.timestamp:6.2f}s] "
            f"Packet {self.id:03d} | {self.protocol:5} | {self.qos:5} | {self.size}B"
        )

    def to_scapy(self):
        ip = IP(src=self.src_ip, dst=self.dst_ip)
        payload = b"X" * self.size

        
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
                dport=443
            ) / payload

        elif self.protocol == "HTTP3":
            pkt = ip / UDP(
                sport=random.randint(1024, 65535),
                dport=443
            ) / payload

        elif self.protocol == "ICMP":
            pkt = ip / ICMP() / payload

        pkt.time = self.timestamp
        return pkt


def packet_generator(env, rate_per_sec=10):
    global speed_multiplier, running

    pid = 0
    base_interval = 1.0 / rate_per_sec

    while running:
        packet = Packet(pid, env.now)

        
        print(packet)

        
        pcap_writer.write(packet.to_scapy())

        pid += 1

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

env.process(packet_generator(env, rate_per_sec=10))

env.run()

pcap_writer.close()

print("Saved to traffic.pcap")