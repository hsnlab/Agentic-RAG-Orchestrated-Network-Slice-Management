import json
import requests

from config import BASE_URL


class SliceAPI:

    def create_slice(self, request_json):

        endpoint = request_json["endpoint"]

        url = BASE_URL + endpoint

        
        print("\n" + "=" * 60)
        print("Calling API:")
        print(url)

        print("\nRequest body:")
        print(json.dumps(request_json["body"], indent=4))
        print("=" * 60)

        response = requests.post(
            "https://postman-echo.com/post",
            json=request_json["body"],
            timeout=30
        )

        response.raise_for_status()

        try:
            return response.json()
        except ValueError:
            return response.text