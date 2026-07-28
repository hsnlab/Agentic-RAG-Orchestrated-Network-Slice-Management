import simpy
import simpy.rt
import random
import threading
import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
from datetime import UTC, datetime


from scapy.all import IP, TCP, UDP, ICMP
from scapy.utils import PcapWriter

from config.robot_profiles import ROBOT_TRAFFIC
from config.sla_profiles import SLA_PROFILES
from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS


class InfluxWriter:
    
    def __init__(self):
        self.bucket = "timestamp"
        self.org = "home"
        self.client = InfluxDBClient(url="http://localhost:8086", token ="5zbCQobqcq3Cv5xo0KV_CTyL89gzIYJov6nHzj1LEelL-IH9LglLEy9aZ_kW5gJPKVtMmUh2iM7hfY1cDMlZRA==", org=self.org)
        self.write_api = self.client.write_api(write_options=SYNCHRONOUS)
        self.measurement_name = (
        f"packet_{datetime.now().strftime('%Y_%m_%d_%H_%M')}"
        )

    def save_packet(self, packet):
        point = (
            Point(self.measurement_name)
            .tag("src_ip", packet.src_ip)
            .tag("dst_ip", packet.dst_ip)
            .tag("protocol", packet.protocol)
            .tag("qos", packet.qos)
            .tag("size", packet.size)
            .tag("timestamp", packet.timestamp)
            .field("packet_id", packet.id)
            
            
        )
        self.write_api.write(bucket=self.bucket, org=self.org, record=point)



# =========================
# SLICE-SPECIFIKUS INDEXEK
# =========================
SCENARIO_INDEX = {
    "normal": 0,
    "peak": 1,
    "emergency": 2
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
        return (
            f"[{self.timestamp.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"Pkt {self.id:05d} | "
            f"{self.protocol:5} | "
            f"{self.qos:5} | "
            f"{self.size:4d}B"
    )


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

    def update_configuration(self,robot_type,scenario):
        self.robot_type = robot_type
        self.scenario = scenario

        self.slice_weights = ROBOT_TRAFFIC[robot_type][scenario]
        total = sum(self.slice_weights.values())

        self.slice_probs = {
                k: v/total
                for k,v in self.slice_weights.items()

       }
        
        print(f"\n[CONFIG UPDATED] Robot={robot_type}, Scenario={scenario}")


    def _get_interarrival_time(self, slice_type):

        sla = SLA_PROFILES[slice_type]

        
        scenario_idx = SCENARIO_INDEX[
            self.scenario
        ]

        
        base_rate = sla["packets_per_sec"][
            scenario_idx
        ]

        
        random_factor = random.uniform(
            0.8,
            1.2
        )

        rate = base_rate * random_factor

        return random.expovariate(rate)
        
    def generate(self, pid, time):

        slice_type = random.choices(
            list(self.slice_probs.keys()),
            weights=list(self.slice_probs.values())
        )[0]

        sla = SLA_PROFILES[slice_type]

        
        protocol = random.choice(
            sla["protocols"]
        )

        
        size = random.randint(
            *sla["packet_size"]
        )

        

        src_prefix, src_min, src_max = sla["src_ip_range"]
        dst_prefix, dst_min, dst_max = sla["dst_ip_range"]

        src_ip = f"{src_prefix}{random.randint(src_min, src_max)}"
        dst_ip = f"{dst_prefix}{random.randint(dst_min, dst_max)}"

        return Packet(
            pid,
            time,
            src_ip,
            dst_ip,
            protocol,
            slice_type,
            size
    )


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
            
        pkt.time = packet.timestamp.timestamp()
        return pkt


# =========================
# STATE
# =========================

class SimulationState:
    def __init__(self):
        self.running = True
        self.paused = False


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

def control(state,generator,output_manager):
    print("started")
    while state.running:
        cmd = input()
        if cmd == 'q':
            state.running = False
            
        elif cmd == 'n':
            state.paused= True
            print("\n Please enter the new congiguration as before\n")
            robot,scenario = select_configuration()
            output_manager.output.close()
            timestamp = datetime.now().strftime("%Y%m%d_%H%M")
            new_file = f"traffic_{robot}_{scenario}_{timestamp}.pcap"
            output_manager.output=PcapOutput(new_file)
            generator.update_configuration(robot,scenario)
            print(f"[NEW OUTPUT] {new_file}")            
            state.paused = False
            
class OutputManager:
    def __init__(self,output):
        self.output = output


# =========================
# PACKET GENERATION PROCESS
# =========================

def packet_process(env, generator, output_manager, state):
    pid = 0
    
    while state.running:
        
        if state.paused:
            yield env.timeout(0.1)
            continue

        packet = generator.generate(pid,datetime.now(UTC))
        influx.save_packet(packet)
        print(packet)
        
        
        scapy_pkt = PacketBuilder.build(packet)
        output_manager.output.write(scapy_pkt)
        
        pid += 1
        
        
        interval = generator._get_interarrival_time(
            packet.qos
        )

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
    
    robot_type, scenario = select_configuration()
    
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    output_file = f"traffic_{robot_type}_{scenario}_{timestamp}.pcap"
    
    
    env = simpy.Environment()
    state = SimulationState()
    
    
    generator = PacketGenerator(robot_type, scenario)
    output = PcapOutput(output_file)
    output_manager = OutputManager(output)
    influx = InfluxWriter()

    
    
    control_thread = threading.Thread(target=control, args=(state,generator,output_manager), daemon=True)
    control_thread.start()
    
    
    env.process(packet_process(env, generator, output_manager, state))
    
    print(f"\n[RUNNING] {robot_type} | {scenario} scenario")
    print(f"[OUTPUT] {output_file}")
    print("[CONTROL] Press 'q' + Enter to stop and save\n")
    print("[CONTROL] Press 'n' + Enter to change the profiles\n")  

    
    
    try:
        env.run()
    except KeyboardInterrupt:
        state.running = False
    
    
    output_manager.output.close()
    print(f"\n[SAVED] {output_file}")