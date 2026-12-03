"""Build the tidy tables the dashboard reads from Epoch AI's AI Chip Imports files.

Run from final_project/:  python prep.py
"""
from pathlib import Path
import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/clean")
OUT.mkdir(parents=True, exist_ok=True)

C = "compute capacity (H100e)"

# keep_default_na=False: Namibia's ISO code "NA" must not be read as missing
by_country = pd.read_csv(RAW / "ai_chip_trade_by_country.csv", keep_default_na=False)
breakdown = pd.read_csv(RAW / "ai_chip_trade_by_country_breakdown.csv", keep_default_na=False)

# ISO-2 -> ISO-3 codes (the map needs ISO-3), taken from the country table bundled with plotly.js
iso = pd.read_csv(RAW / "iso2_iso3.csv", keep_default_na=False)
ISO3 = dict(zip(iso["iso2"], iso["iso3"]))

# Hong Kong and Macau are merged into China (author's choice). Their 5th/95th percentiles are added to China's,
# which slightly overstates the width of the range; both are tiny next to China (about 600 of 2.7M H100e).
MERGE = {"Hong Kong": "China", "Macau": "China"}
NUM = [c for c in by_country.columns if c not in ("Quarter", "Country", "Country code", "Provisional")]
by_country["Country"] = by_country["Country"].replace(MERGE)
by_country = (by_country.groupby(["Quarter", "Country"], as_index=False, sort=False)
              .agg({**{c: "sum" for c in NUM}, "Country code": "first"}))
breakdown["Country"] = breakdown["Country"].replace(MERGE)

country = pd.DataFrame({
    "quarter": by_country["Quarter"],
    "country": by_country["Country"],
    "iso3": by_country["Country code"].map(ISO3).fillna(""),     # "" = not a single map area (EU, Unspecified, ...)
    "h100e": by_country[f"Cumulative {C}"],
    "h100e_low": by_country[f"Cumulative {C} (low)"],
    "h100e_high": by_country[f"Cumulative {C} (high)"],
    "units": by_country["Cumulative number of units"],
    "value_usd": by_country["Cumulative trade value (USD)"],
})
country.to_csv(OUT / "country_quarter.csv", index=False)

# chip origin: cumulative H100e per country, quarter and chip designer (Epoch gives no ranges at this level)
designer = (breakdown.groupby(["Quarter", "Country", "Designer"], as_index=False)[f"Cumulative {C}"].sum()
            .rename(columns={"Quarter": "quarter", "Country": "country", "Designer": "designer",
                             f"Cumulative {C}": "h100e"}))
designer = designer[designer["h100e"] > 0]
designer.to_csv(OUT / "designer_quarter.csv", index=False)

last = country["quarter"].max()
print(f"{country['country'].nunique()} countries, {country['quarter'].nunique()} quarters, last {last}")
print(f"world total {country.loc[country['quarter'] == last, 'h100e'].sum() / 1e6:.1f}M H100e")
