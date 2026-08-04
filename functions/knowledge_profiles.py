from itertools import combinations

KNOWLEDGE_FOLDERS = [
    "api",
    "parameters",
    "standards",
    "defaults",
    "profiles",
    "informations",
]

PROFILE_CONFIGS = {}

index = 1

for r in range(1, len(KNOWLEDGE_FOLDERS) + 1):
    for combo in combinations(KNOWLEDGE_FOLDERS, r):
        PROFILE_CONFIGS[str(index)] = list(combo)
        index += 1


def choose_profile():

    print("\nAvailable Knowledge Profiles\n")

    for key, value in PROFILE_CONFIGS.items():
        print(f"{key:>2} - {' + '.join(value)}")

    choice = input("\nChoose profile: ")

    return PROFILE_CONFIGS.get(choice, PROFILE_CONFIGS[str(len(PROFILE_CONFIGS))])