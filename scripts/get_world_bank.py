"""Télécharge les indicateurs Banque mondiale utilisés par le cas 1 (API publique, sans compte)."""
import json
import urllib.request
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "raw"
INDICATORS = {
    "SI.POV.DDAY": "poverty_rate_300",       # part de la population sous 3,00 $ par jour (PPA 2021)
    "SP.POP.TOTL": "population",
    "FX.OWN.TOTL.ZS": "account_ownership",    # part des 15 ans et plus avec un compte (Findex)
    "SL.EMP.VULN.ZS": "vulnerable_employment", # indépendants et aides familiaux, % de l emploi
    "SL.AGR.EMPL.ZS": "agriculture_employment" # part de l emploi dans l agriculture
}


def fetch(url, tries=4):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                return json.loads(r.read().decode("utf-8"))
        except (TimeoutError, OSError):
            if attempt == tries - 1:
                raise


def main():
    countries = fetch("https://api.worldbank.org/v2/country?format=json&per_page=400")[1]
    meta = pd.DataFrame([{"iso3": c["id"], "iso2": c["iso2Code"], "wb_name": c["name"],
                          "wb_region": c["region"]["value"].strip()} for c in countries])
    meta = meta[meta.wb_region != "Aggregates"]
    meta.to_csv(OUT / "wb_countries.csv", index=False)
    rows = []
    for code, name in INDICATORS.items():
        url = f"https://api.worldbank.org/v2/country/all/indicator/{code}?format=json&per_page=1000&date=2010:2019"
        first = fetch(url)
        data = first[1]
        for page in range(2, first[0]["pages"] + 1):
            data += fetch(f"{url}&page={page}")[1]
        rows += [{"iso3": x["countryiso3code"], "year": int(x["date"]), "indicator": name, "value": x["value"]}
                 for x in data if x["value"] is not None and x["countryiso3code"]]
    pd.DataFrame(rows).to_csv(OUT / "wb_indicators.csv", index=False)
    print(len(meta), "pays,", len(rows), "valeurs")


if __name__ == "__main__":
    main()
