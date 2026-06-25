import simpy
import simpy.rt
import random
import threading
import sys
sys.path.append("..")
from datetime import UTC, datetime
import time



from scapy.all import IP, TCP, UDP, ICMP
from scapy.utils import PcapWriter

from config.robot_profiles import ROBOT_TRAFFIC
from config.sla_profiles import SLA_PROFILES
import decision_engine
from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS


from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS
from datetime import datetime
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import os
from sentence_transformers import SentenceTransformer
import chromadb







class InfluxWriter:

    def __init__(self):
        self.bucket = "timestamp"
        self.org = "home"

        self.client = InfluxDBClient(
            url="http://localhost:8086",
            token="5zbCQobqcq3Cv5xo0KV_CTyL89gzIYJov6nHzj1LEelL-IH9LglLEy9aZ_kW5gJPKVtMmUh2iM7hfY1cDMlZRA==",
            org=self.org
        )

        self.write_api = self.client.write_api(write_options=SYNCHRONOUS)

        self.measurement_name = f"packet_{datetime.now().strftime('%Y_%m_%d_%H_%M')}"

    def save_packet(self, packet, robot_type, scenario):

        point = (
            Point(self.measurement_name)
            .tag("src_ip", packet.src_ip)
            .tag("dst_ip", packet.dst_ip)
            .tag("protocol", packet.protocol)
            .tag("qos", packet.qos)
            .tag("robot_type", robot_type)
            .tag("scenario", scenario)
            .field("size", packet.size)   
            .field("packet_id", packet.id)
            .time(packet.timestamp)
        )

        self.write_api.write(
            bucket=self.bucket,
            org=self.org,
            record=point
        )



# =========================
# SLICE-SPECIFIKUS INDEXEK
# =========================
SCENARIO_INDEX = {
    "normal": 0,
    "peak": 1,
    "emergency": 2
}
class FeatureAggregator:

    def __init__(self, influx):
        self.influx = influx
        self.query_api = influx.client.query_api()

    def query_window(self, seconds=60):

        stop = datetime.now(timezone.utc)
        start = stop - timedelta(seconds=seconds)

        query = f'''
        from(bucket:"timestamp")
        |> range(start: {start.isoformat()}, stop: {stop.isoformat()})
        |> filter(fn: (r) => r._measurement =~ /packet_.*/)
        '''

        tables = self.query_api.query(query, org="home")

        packets = []
        for table in tables:
            for record in table.records:
                packets.append(record.values)

        return packets
    
from collections import Counter

class FeatureCollector:

    def __init__(self):
        self.packets = []

    def add(self, packet):
        self.packets.append(packet)

    def clear(self):
        self.packets = []

def retrieve_similar_snapshots(features, k=5):

    doc = build_rag_document(features)

    query_embedding = model.encode(doc)

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=k,
        where={
            "slice_type": features["slice_type"]
        }
    )

    return results


def build_features(
        packets,
        slice_type,
        robot_type,
        scenario
):

    packets = [
        p
        for p in packets
        if p.qos == slice_type
    ]

    if not packets:
        return None

    total = len(packets)

    sizes = [p.size for p in packets]

    protocols = [p.protocol for p in packets]

    src_ips = [p.src_ip for p in packets]

    dst_ips = [p.dst_ip for p in packets]

    counter = Counter(protocols)

    expected_pps = SLA_PROFILES[slice_type]["packets_per_sec"][scenario]

    actual_pps = total / 60

    load_ratio = actual_pps / expected_pps

    return {

        "slice_type": slice_type,
        "robot_type": robot_type,
        "scenario": scenario,

        "packet_count": total,

        "pps": actual_pps,

        "avg_packet_size": sum(sizes) / len(sizes),

        "max_packet_size": max(sizes),

        "udp_ratio": counter["UDP"] / total,

        "quic_ratio": counter["QUIC"] / total,

        "tcp_ratio": counter["TCP"] / total,

        "unique_src_ips": len(set(src_ips)),

        "unique_dst_ips": len(set(dst_ips)),

        "load_ratio": load_ratio
    }

def build_rag_document(f):

    state = (
        "underloaded" if f["load_ratio"] < 0.8 else
        "normal" if f["load_ratio"] < 1.2 else
        "overloaded"
    )

    return f"""
Network Slice Operational Report

Slice Type: {f['slice_type']}
Robot Type: {f['robot_type']}
Scenario: {f['scenario']}

Traffic:
- Packet rate: {f['pps']:.1f} pps
- Packet count (window): {f['packet_count']}

Packet Characteristics:
- Avg size: {f['avg_packet_size']:.0f} bytes
- Max size: {f['max_packet_size']} bytes

Protocol mix:
- UDP: {f['udp_ratio']*100:.1f}%
- QUIC: {f['quic_ratio']*100:.1f}%

Network activity:
- Unique sources: {f['unique_src_ips']}
- Unique destinations: {f['unique_dst_ips']}

SLA analysis:
- Load ratio: {f['load_ratio']:.2f}
- Operational state: {state}

This slice supports {f['robot_type']} traffic under {f['scenario']} conditions.
"""

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

client = chromadb.PersistentClient(
    path="./vector_db"
)

collection = client.get_or_create_collection(
    "slice_snapshots"
)

def snapshot_loop(collector, generator):
    snapshot_dir = "snapshots"
    if not os.path.exists(snapshot_dir):
        os.makedirs(snapshot_dir)

    while True:
        time.sleep(60)

        for slice_type in ["URLLC", "eMBB", "mMTC"]:
            features = build_features(
                packets=collector.packets,
                slice_type=slice_type,
                robot_type=generator.robot_type,
                scenario=generator.scenario
            )

            if features:
                # 1. JSON mentés
                timestamp = datetime.now().strftime("%Y%m%d_%H%M")
                filename = f"{snapshot_dir}/snapshot_{slice_type}_{timestamp}.json"
                with open(filename, "w", encoding="utf-8") as f:
                    json.dump(features, f, indent=4, ensure_ascii=False)
                print(f"[SNAPSHOT SAVED] {filename}")
                results = retrieve_similar_snapshots(features)

            print("\n===== RETRIEVAL =====")

            for doc in results["documents"][0]:
                print(doc[:300])
                print("----------------")

                # 2. RAG dokumentum és Embedding
                doc = build_rag_document(features)
                retrieved_docs = retrieve_context(doc)

                decision = decision_engine.make_decision(
                    features,
                    retrieved_docs
                )

                print(decision)
                embedding = model.encode(doc)

                # A változó itt van definiálva
                snapshot_id = f"{slice_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

                # Az add hívásnak ugyanazon a szinten kell lennie, mint a snapshot_id-nak
                collection.add(
                    ids=[snapshot_id],
                    documents=[doc],
                    metadatas=[features],
                    embeddings=[embedding.tolist()]
                )

                print(f"[EMBEDDED] {snapshot_id}")
                print(doc)

        collector.clear()

def retrieve_context(query_text):

    emb = model.encode(query_text)

    results = collection.query(
        query_embeddings=[emb.tolist()],
        n_results=5
    )

    return results["documents"][0]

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
        
        base_rate = sla["packets_per_sec"][self.scenario]

        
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

        packet = generator.generate(pid, datetime.now(UTC))

        collector.add(packet)

        influx.save_packet(
            packet,
            generator.robot_type,
            generator.scenario
        )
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
    collector = FeatureCollector()

    
    
    control_thread = threading.Thread(target=control, args=(state,generator,output_manager), daemon=True)
    control_thread.start()
    snapshot_thread = threading.Thread(target=snapshot_loop, args=(collector,generator), daemon=True)
    snapshot_thread.start()
    
    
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