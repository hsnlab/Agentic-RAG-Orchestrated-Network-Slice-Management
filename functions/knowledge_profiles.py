# A konfigurációt külön tároljuk
PROFILE_CONFIGS = {
    "1": ["api"],
    "2": ["parameters"],
    "3": ["standards"],
    "4": ["defaults"],
    "5": ["profiles"],
    "6": ["api", "parameters"],
    "7": ["api", "profiles"],
    "8": ["api", "defaults"],
    "9": ["api", "standards"],
    "10": ["parameters", "standards"],
    "11": ["parameters", "profiles"],
    "12": ["parameters", "defaults"],
    "13": ["standards", "profiles"],
    "14": ["standards", "defaults"],
    "15": ["defaults", "profiles"],
    "16": ["api", "parameters", "standards"],
    "17": ["api", "parameters", "profiles"],
    "18": ["api", "parameters", "defaults"],
    "19": ["api", "standards", "profiles"],
    "20": ["api", "standards", "defaults"],
    "21": ["api", "profiles", "defaults"],
    "22": ["parameters", "standards", "profiles"],
    "23": ["parameters", "standards", "defaults"],
    "24": ["parameters", "profiles", "defaults"],
    "25": ["standards", "profiles", "defaults"],
    "26": ["api", "parameters", "standards", "defaults"],
    "27": ["api", "parameters", "standards", "profiles"],
    "28": ["api", "parameters", "defaults", "profiles"],
    "29": ["api", "standards", "defaults", "profiles"],
    "30": ["parameters", "standards", "defaults", "profiles"],
    "31": ["api", "parameters", "standards", "defaults", "profiles"],
}

def choose_profile():
    print("\nAvailable knowledge profiles:\n")
    for key, categories in PROFILE_CONFIGS.items():
        print(f"{key} - {'_'.join(categories).upper()}")
    print("31 - FULL")

    
    choice = input("\nChoose profile: ")

    
    full_list = ["api", "parameters", "standards", "defaults", "profiles"]
    categories = PROFILE_CONFIGS.get(choice, full_list)
    
    return {"categories": categories}