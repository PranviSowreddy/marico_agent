"""Print OpenRouter spend so far (this call itself is free)."""
import json
import os
import urllib.request

from dotenv import load_dotenv

from app import config

load_dotenv(config.ROOT / ".env")


def usage() -> dict:
    req = urllib.request.Request("https://openrouter.ai/api/v1/key",
                                 headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
    return json.load(urllib.request.urlopen(req, timeout=15))["data"]


if __name__ == "__main__":
    d = usage()
    print(f"OpenRouter usage ${d['usage']:.4f} of limit ${d['limit']} (remaining ${d['limit_remaining']:.4f})")
