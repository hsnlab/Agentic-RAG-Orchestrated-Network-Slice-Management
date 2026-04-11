import simpy
import simpy.rt
import random
import threading
import sys
sys.path.append("..")

from scapy.all import IP, TCP, UDP, ICMP
from scapy.utils import PcapWriter

from config.robot_profiles import ROBOT_TRAFFIC
from config.sla_profiles import SLA_PROFILES


# =========================
# SLICE-SPECIFIKUS RATE-EK
# =========================

SLICE_BASE_RATES = {
    "URLLC": {
        "normal": 200,
        "peak": 500,
        "emergency": 100
    },
    "eMBB": {
        "normal": 100,
        "peak": 300,
        "emergency": 50
    },
    "mMTC": {
        "normal": 5,
        "peak": 20,
        "emergency": 50
    }
}


# =========================
# MODELL
# =========================

class Packet:
    def __init__(self, pid, timestamp, src_ip, dst_ip, protocol, qos, size):
        self.id = pid
        self.timestamp = timestamp
        self.src_ip = src_ip
        self.dst_ip = dst_ip
        self.protocol = protocol
        self.qos = qos
        self.size = size

    def __repr__(self):
        return f"[{self.timestamp:8.3f}s] Pkt {self.id:05d} | {self.protocol:5} | {self.qos:5} | {self.size:4d}B"


# =========================
# GENERATOR
# =========================

class PacketGenerator:
    def __init__(self, robot_type, scenario):
        self.robot_type = robot_type
        self.scenario = scenario
        self.slice_weights = ROBOT_TRAFFIC[robot_type][scenario]
        total = sum(self.slice_weights.values())
        self.slice_probs = {k: v/total for k, v in self.slice_weights.items()}
        
    def _get_interarrival_time(self, slice_type):
        rate = SLICE_BASE_RATES[slice_type][self.scenario]
        return random.expovariate(rate)  
        
    def generate(self, pid, time):
        
        slice_type = random.choices(
            list(self.slice_probs.keys()),
            weights=list(self.slice_probs.values())
        )[0]
        
        
        sla = SLA_PROFILES[slice_type]
        
        # Packet paraméterek
        protocol = random.choice(sla["protocols"])
        size = random.randint(*sla["packet_size"])
        
        
        if random.random() < 0.5:
            src_ip = f"10.0.0.{random.randint(1,100)}"
            dst_ip = f"10.0.1.{random.randint(1,100)}"
        else:
            src_ip = f"10.0.1.{random.randint(1,100)}"
            dst_ip = f"10.0.0.{random.randint(1,100)}"
        
        return Packet(pid, time, src_ip, dst_ip, protocol, slice_type, size)


# =========================
# TRANSFORMER (Scapy packet)
# =========================

class PacketBuilder:
    @staticmethod
    def build(packet):
        ip = IP(src=packet.src_ip, dst=packet.dst_ip)
        payload = b"X" * packet.size
        
        if packet.protocol == "TCP":
            pkt = ip / TCP(sport=random.randint(1024, 65535), dport=random.choice([80, 443])) / payload
        elif packet.protocol == "UDP":
            pkt = ip / UDP(sport=random.randint(1024, 65535), dport=random.choice([53, 123, 5000])) / payload
        elif packet.protocol == "QUIC":
            pkt = ip / UDP(sport=random.randint(1024, 65535), dport=443) / payload
        elif packet.protocol == "ICMP":
            pkt = ip / ICMP() / payload
        else:
            pkt = ip / payload
            
        pkt.time = packet.timestamp
        return pkt


# =========================
# STATE
# =========================

class SimulationState:
    def __init__(self):
        self.running = True


# =========================
# OUTPUT
# =========================

class PcapOutput:
    def __init__(self, filename):
        self.writer = PcapWriter(filename, append=False, sync=True)
        
    def write(self, packet):
        self.writer.write(packet)
        
    def close(self):
        self.writer.close()


# =========================
# CONTROL
# =========================

def control(state):
    """Kilépés 'q' billentyűre"""
    while state.running:
        cmd = input()
        if cmd == 'q':
            state.running = False
            print("\nStopping simulation...")


# =========================
# PACKET GENERATION PROCESS
# =========================

def packet_process(env, generator, output, state):
    pid = 0
    
    while state.running:
        # Packet generálás
        packet = generator.generate(pid, env.now)
        print(packet)
        
        # Scapy packet build és mentés
        scapy_pkt = PacketBuilder.build(packet)
        output.write(scapy_pkt)
        
        pid += 1
        
        # Következő packet időzítése (random slice választás)
        next_slice = random.choices(
            list(generator.slice_probs.keys()),
            weights=list(generator.slice_probs.values())
        )[0]
        
        interval = generator._get_interarrival_time(next_slice)
        yield env.timeout(interval)


# =========================
# CONFIGURATION SELECTION
# =========================

def select_configuration():
    print("\n" + "="*50)
    print("PACKET GENERATOR - Smart City Use Case")
    print("="*50)
    print("Robots: AGV, RoboticArm, Drone")
    print("Scenarios: normal, peak, emergency")
    print("-"*50)
    
    while True:
        user_input = input("\nEnter robot,scenario (e.g., AGV,normal): ")
        
        try:
            robot, scenario = user_input.split(",")
            robot = robot.strip()
            scenario = scenario.strip()
            
            valid_robots = ["AGV", "RoboticArm", "Drone"]
            valid_scenarios = ["normal", "peak", "emergency"]
            
            if robot not in valid_robots:
                print(f"Invalid robot. Choose: {valid_robots}")
                continue
            if scenario not in valid_scenarios:
                print(f"Invalid scenario. Choose: {valid_scenarios}")
                continue
                
            return robot, scenario
            
        except ValueError:
            print("Invalid format. Use: robot,scenario")


# =========================
# MAIN
# =========================

if __name__ == "__main__":
    # Konfiguráció
    robot_type, scenario = select_configuration()
    
    # Output fájl név
    output_file = f"traffic_{robot_type}_{scenario}.pcap"
    
    # Simulációs környezet
    env = simpy.rt.RealtimeEnvironment(factor=1.0)
    state = SimulationState()
    
    # Generátor és output
    generator = PacketGenerator(robot_type, scenario)
    output = PcapOutput(output_file)
    
    # Control thread
    control_thread = threading.Thread(target=control, args=(state,), daemon=True)
    control_thread.start()
    
    # Packet generáló process
    env.process(packet_process(env, generator, output, state))
    
    print(f"\n[RUNNING] {robot_type} | {scenario} scenario")
    print(f"[OUTPUT] {output_file}")
    print("[CONTROL] Press 'q' + Enter to stop and save\n")
    
    # Futtatás
    try:
        env.run()
    except KeyboardInterrupt:
        state.running = False
    
    # Cleanup
    output.close()
    print(f"\n[SAVED] {output_file}")