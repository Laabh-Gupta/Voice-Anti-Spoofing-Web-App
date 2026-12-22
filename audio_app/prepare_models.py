"""Stage pinned weights once. Inference never needs a Hub connection."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prepare():
    print("The compact checkpoint is included in this repository.")

if __name__ == "__main__":
    prepare()
