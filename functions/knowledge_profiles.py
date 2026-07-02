from knowledge_profiles import *


def choose_profile():

    print("\nAvailable knowledge profiles:\n")

    print("1 - API_ONLY")
    print("2 - PARAMETERS_ONLY")
    print("3 - STANDARDS_ONLY")
    print("4 - API_PARAMETERS")
    print("5 - API_STANDARDS")
    print("6 - PARAMETERS_STANDARDS")
    print("7 - FULL")
    print("8 - Custom folders")

    choice = input("\nChoose profile: ")

    if choice == "1":
        return {
            "categories": [
                "api",
                
            ]
        }

    elif choice == "2":
        return {
            "categories": [
                "parameters"
            ]
        }

    elif choice == "3":
        return {
            "categories": [
                "standards"
            ]
        }

    elif choice == "4":
        return {
            "categories": [
                "parameters",
                "api"
            ]
        }
    elif choice == "5":
        return {
            "categories": [
                "standards",
                "api"
            ]
        }
    elif choice == "6":
        return {
            "categories": [
                "parameters",
                "standards"
            ]
        }
    elif choice == "7":
        return {
            "categories": [
                "parameters",
                "api",
                "standards"
            ]
        }

    elif choice == "8":

        folders = input(
            "Enter folders separated by comma (api,parameters,standards): "
        )

        folders = [
            folder.strip()
            for folder in folders.split(",")
        ]

        return {
            "categories": folders
        }

    else:
        print("Unknown option. Using FULL.")
        return {
            "categories": [
                "parameters",
                "api",
                "standards"
            ]
        }
    
