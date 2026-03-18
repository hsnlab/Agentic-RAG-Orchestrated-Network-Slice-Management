import simpy
import simpy.rt
import random
import threading


PROTOCOLS = ["UDP", "TCP", "QUIC", "HTTP3", "ICMP"]
PROTOCOL_WEIGHTS = [0.35, 0.25, 0.30, 0.08, 0.02]

QOS_CLASSES = ["URLLC", "eMBB", "mMTC"]
QOS_WEIGHTS = [0.2, 0.5, 0.3]


speed_multiplier = 1.0
running = True



class Packet:
    def __init__(self, pid, time):
        self.id = pid
        self.timestamp = time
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



def packet_generator(env, rate_per_sec=10):
    global speed_multiplier, running

    pid = 0
    base_interval = 1.0 / rate_per_sec

    while running:
        packet = Packet(pid, env.now)
        print(packet)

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