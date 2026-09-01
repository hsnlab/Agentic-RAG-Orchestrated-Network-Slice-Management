import json
import requests


class SliceAPI:

    def create_slice(self, request_json):

        print("\n" + "=" * 60)
        print("Calling test API:")
        print("https://postman-echo.com/post")

        print("\nRequest body:")
        print(json.dumps(request_json, indent=4))

        print("=" * 60)

        response = requests.post(
            "https://postman-echo.com/post",
            json=request_json,
            timeout=30
        )

        response.raise_for_status()

        try:
            return response.json()
        except ValueError:
            return response.text
