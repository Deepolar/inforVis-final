# Where do the world's AI chips go?

An interactive dashboard of global AI compute by country, 2022–2026, built for CS-GY 6313 Information Visualization (Final Project).

Live dashboard: https://inforvis-final.onrender.com/ (free hosting; the first load can take about a minute)

## What it shows

Four linked views of estimated AI chip imports, measured in H100-equivalents (H100e):

- **V1 Where**: world map in five bins, used to select countries
- **V2 How much**: log-scale ranking with 90% ranges (5th–95th percentile)
- **V3 When**: cumulative compute over time, in H100e or as a share of the world, with US export-control dates
- **V4 From whom**: chip designers behind one country's compute

## Dependencies

- Python 3.12
- Dash 4.4.1, Plotly 7.1.0, pandas 3.0.6, numpy 2.5.2 (pinned in `dashboard/requirements.txt`)
- gunicorn, only for hosting

## Run locally

```bash
pip install -r dashboard/requirements.txt
cd dashboard
python app.py
```

Then open http://127.0.0.1:8050/.

## Example usage

- Click a country on the map or a row or name in the ranking to add it (up to five); click again, or press × on its tag under the status line, to remove it.
- Drag across quarters in V3 to set a time window; every view updates to that window. Press Reset to clear it.
- Switch V3 between H100e and Share of world.
- V4 shows the most recently clicked country.

## Data

`data/raw/` holds the original files and `data/clean/` the tables the dashboard reads. To rebuild the clean tables:

```bash
python prep.py
```

Source: Epoch AI, "Data on AI chip imports", 2026, https://epoch.ai/data/ai-chip-imports (CC BY). The values are modelled estimates of chips kept in each country after declared re-exports, not an inventory of installed chips.

## Files

- `prep.py`: cleans the raw data
- `dashboard/app.py`: the Dash app (layout, four views, linked selection)
- `dashboard/assets/style.css`: page layout
- `dashboard/requirements.txt`: dependencies
