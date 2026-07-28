# ROBOT TRAFFIC PROFILES
# A számok a slice-ok közötti FORGALMI ARÁNYOKAT jelentik (nem pps-t!)
# Minél nagyobb a szám, annál több packet generálódik abból a slice-ból

ROBOT_TRAFFIC = {

    "AGV": {
        "normal": {
            "URLLC": 80,    
            "eMBB": 15,     
            "mMTC": 5       
        },
        "peak": {
            "URLLC": 70,   
            "eMBB": 25,     
            "mMTC": 5       
        },
        "emergency": {
            "URLLC": 90,    
            "eMBB": 5,      
            "mMTC": 5       
        }
    },

    "RoboticArm": {
        "normal": {
            "URLLC": 90,    
            "mMTC": 10      
        },
        "peak": {
            "URLLC": 95,    
            "mMTC": 5       
        },
        "emergency": {
            "URLLC": 99,    
            "mMTC": 1       
        }
    },

    "Drone": {
        "normal": {
            "eMBB": 70,     
            "URLLC": 20,    
            "mMTC": 10      
        },
        "peak": {
            "eMBB": 80,     
            "URLLC": 15,    
            "mMTC": 5       
        },
        "emergency": {
            "URLLC": 80,    
            "eMBB": 15,     
            "mMTC": 5       
        }
    }
}