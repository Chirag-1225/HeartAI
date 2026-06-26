import requests
import time

URL = "http://127.0.0.1:5000/health"

print("Starting Heart Disease Dashboard monitor. Press Ctrl+C to stop.")
while True:
    try:
        response = requests.get(URL, timeout=5)
        if response.status_code == 200 and response.json().get("status") == "healthy":
            print("SAFE: Flask app is running and model is available.")
        else:
            print(f"WARNING: Health check response = {response.text}")
    except requests.exceptions.RequestException as error:
        print(f"CRITICAL: Service is down. Error: {error}")
    time.sleep(10)
