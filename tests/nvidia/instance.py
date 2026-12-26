# SPDX-License-Identifier: BSD-3-Clause
"""Use the instance's own restricted key. Never follow redirects with the key."""
import http.client
import json
import os
import sys


def main(action):
    instance = os.environ["CONTAINER_ID"]
    method = {"show": "GET", "destroy": "DELETE"}[action]
    connection = http.client.HTTPSConnection("console.vast.ai", timeout=10)
    connection.request(method, f"/api/v0/instances/{instance}/",
                       headers={"Authorization": "Bearer " + os.environ["CONTAINER_API_KEY"]})
    response = connection.getresponse()
    if response.status != 200:
        return False
    data = json.load(response)
    if action == "show":
        return str(data["instances"]["id"]) == instance
    return data.get("success") is True


if __name__ == "__main__":
    raise SystemExit(0 if main(sys.argv[1]) else 1)
