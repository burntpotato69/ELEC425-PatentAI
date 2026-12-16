
import requests
from bs4 import BeautifulSoup
from pathlib import Path
import time

PATENTS = [
    "US12484807B2",
    "US12385980B1",
    "US12603467B2",
    "US12594836B2",
    "US12375963B2",
    "US12225330B2",
    "US12146795B2",
    "US12608837B2",
    "US12255560B2",
    "US12236901B2"
]

Path("disclosures").mkdir(exist_ok=True)
Path("reference_claims").mkdir(exist_ok=True)

for patent_id in PATENTS:

    print(f"Downloading {patent_id}...")

    url = f"https://patents.google.com/patent/{patent_id}/en"

    try:
        response = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=30
        )
        response.raise_for_status()

        soup = BeautifulSoup(
            response.text, "html.parser"
        )

        description = soup.find(
            "section", itemprop="description"
        )

        if description is None:
            description = soup.select_one(
                "div.description"
            )

        claims = soup.find(
            "section", itemprop="claims"
        )

        if claims is None:
            claims = soup.select_one("div.claims")

        if description is None or claims is None:
            print("Could not extract sections.")
            continue

        description_text = description.get_text(
            separator="\n", strip=True
        )

        claims_text = claims.get_text(
            separator="\n", strip=True
        )

        Path(
            f"disclosures/{patent_id}.txt"
        ).write_text(
            description_text, encoding="utf-8"
        )

        Path(
            f"reference_claims/{patent_id}.txt"
        ).write_text(
            claims_text, encoding="utf-8"
        )

        print(f"Saved {patent_id}")
        print(f"Description: {len(description_text)} characters")

    except Exception as e:
        print(f"Error: {e}")

    time.sleep(2)

print("Download complete.")
