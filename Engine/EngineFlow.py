import simpy
import simpy.rt
import random
import threading
import ipaddress


PROTOCOLS = ["UDP", "TCP", "QUIC", "HTTP3"]
PROTOCOL_WEIGHTS = [0.3, 0.3, 0.3, 0.1]

speed_multiplier = 1.0
running = True


def random_ip():
    return str(ipaddress.IPv4Address(random.randint(0x0B000000, 0xDF000000)))
    


class Flow:
    def __init__(self, fid, time):
        self.id = fid
        self.timestamp = time

        self.src_ip = random_ip()
        self.dst_ip = random_ip()

        self.protocol = random.choices(PROTOCOLS, PROTOCOL_WEIGHTS)[0]

        
        self.duration = random.uniform(1, 120)

        
        self.bytes_per_sec = random.uniform(1e4, 5e6)  # 10 KB/s – 5 MB/s
        self.packets_per_sec = random.uniform(10, 1000)

        
        self.flow_iat_mean = random.uniform(1, 100)
        self.flow_iat_std = random.uniform(0.1, 50)

        self.fwd_iat_mean = random.uniform(1, 80)
        self.bwd_iat_mean = random.uniform(1, 80)

       
        self.active_mean = random.uniform(0.5, 10)
        self.active_std = random.uniform(0.1, 5)

        self.idle_mean = random.uniform(0.5, 20)
        self.idle_std = random.uniform(0.1, 10)

    def __repr__(self):
        return (
            f"[{self.timestamp:6.2f}s] Flow {self.id:03d}\n"
            f"  {self.src_ip} → {self.dst_ip} | {self.protocol}\n"
            f"  Duration: {self.duration:.2f}s\n"
            f"  Rate: {self.bytes_per_sec/1e6:.2f} MB/s | {self.packets_per_sec:.1f} pkt/s\n"
            f"  IAT: mean={self.flow_iat_mean:.2f}ms std={self.flow_iat_std:.2f}\n"
            f"  Fwd/Bwd IAT: {self.fwd_iat_mean:.2f} / {self.bwd_iat_mean:.2f}\n"
            f"  Active: {self.active_mean:.2f}s (±{self.active_std:.2f})\n"
            f"  Idle: {self.idle_mean:.2f}s (±{self.idle_std:.2f})\n"
        )


def flow_generator(env, rate_per_sec=2):
    global speed_multiplier, running

    fid = 0
    base_interval = 1.0 / rate_per_sec

    while running:
        flow = Flow(fid, env.now)
        print(flow)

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