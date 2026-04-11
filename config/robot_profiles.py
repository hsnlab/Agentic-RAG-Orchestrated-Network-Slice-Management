# ROBOT TRAFFIC PROFILES
# A számok a slice-ok közötti FORGALMI ARÁNYOKAT jelentik (nem pps-t!)
# Minél nagyobb a szám, annál több packet generálódik abból a slice-ból

ROBOT_TRAFFIC = {

    "AGV": {
        "normal": {
            "URLLC": 80,    # 80% URLLC (vezérlés)
            "eMBB": 15,     # 15% eMBB (kamera)
            "mMTC": 5       # 5% mMTC (szenzorok)
        },
        "peak": {
            "URLLC": 70,    # 70% (csúcsban is vezérlés a fő)
            "eMBB": 25,     # 25% (több videó)
            "mMTC": 5       # 5% (szenzorok konstans)
        },
        "emergency": {
            "URLLC": 90,    # 90% (biztonsági vezérlés)
            "eMBB": 5,      # 5% (kevesebb videó)
            "mMTC": 5       # 5% (szenzorok)
        }
    },

    "RoboticArm": {
        "normal": {
            "URLLC": 90,    # 90% vezérlés
            "mMTC": 10      # 10% állapotjelentés
        },
        "peak": {
            "URLLC": 95,    # 95% (gyorsabb műveletek)
            "mMTC": 5       # 5% (ritkább állapotjelentés)
        },
        "emergency": {
            "URLLC": 99,    # 99% (vészstop, csak vezérlés)
            "mMTC": 1       # 1% (minimális)
        }
    },

    "Drone": {
        "normal": {
            "eMBB": 70,     # 70% videó stream
            "URLLC": 20,    # 20% vezérlés
            "mMTC": 10      # 10% telemetria
        },
        "peak": {
            "eMBB": 80,     # 80% (több kamera, 4K)
            "URLLC": 15,    # 15% vezérlés
            "mMTC": 5       # 5% telemetria
        },
        "emergency": {
            "URLLC": 80,    # 80% (vészmanőver, elsőbbség)
            "eMBB": 15,     # 15% (csak kritikus kép)
            "mMTC": 5       # 5% (GPS, magasság)
        }
    }
}