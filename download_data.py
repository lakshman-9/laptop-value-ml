"""Download the public laptop catalog used to train this project."""
from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/arigourumsah/Laptop_Price_Prediction/main/data/raw/laptop_price.csv"
SHA256 = "c72e35e4e63ea17c040c7925e0deeecdc649f87a19edaf4e788c199f8d0ef04c"
DESTINATION = Path(__file__).resolve().parent / "data" / "laptop_price.csv"


def main() -> None:
    with urlopen(URL, timeout=30) as response:
        content = response.read()
    actual = hashlib.sha256(content).hexdigest()
    if actual != SHA256:
        raise ValueError(f"Dataset checksum changed: {actual}")
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_bytes(content)
    print(f"Saved {DESTINATION}")


if __name__ == "__main__":
    main()
