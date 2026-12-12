from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, State, ctx, ALL, no_update

DATA = Path(__file__).resolve().parent.parent / "data" / "clean"

country = pd.read_csv(DATA / "country_quarter.csv", keep_default_na=False)
designer = pd.read_csv(DATA / "designer_quarter.csv", keep_default_na=False)
QUARTERS = sorted(country["quarter"].unique())


def q_date(q):
    """'2023 Q4' -> middle of that quarter, so lines and selections sit on a real time axis."""
    y, n = q.split(" Q")
    return pd.Timestamp(int(y), 3 * int(n) - 1, 15)


country["date"] = country["quarter"].map(q_date)
DATE_Q = {q_date(q): q for q in QUARTERS}         # date -> "2025 Q2" for hover labels
# share of world: each value (estimate and both percentiles) divided by the world point estimate of that quarter
WORLD = country.groupby("quarter")["h100e"].sum()
for col in ("h100e", "h100e_low", "h100e_high"):
    country[f"{col}_share"] = country[col] / country["quarter"].map(WORLD)
designer["date"] = designer["quarter"].map(q_date)

# ---------------- map areas ----------------
# The EU is reported as one importer; its member states have no rows of their own, so every member state
# is drawn with the EU value and clicking one selects "European Union".
EU = ["AUT", "BEL", "BGR", "HRV", "CYP", "CZE", "DNK", "EST", "FIN", "FRA", "DEU", "GRC", "HUN", "IRL",
      "ITA", "LVA", "LTU", "LUX", "MLT", "NLD", "POL", "PRT", "ROU", "SVK", "SVN", "ESP", "SWE"]
# Taiwan is drawn as part of China (author's choice); Taiwan has no row in the data, so China's
# numbers are unchanged.
EXTRA_AREAS = {iso: "European Union" for iso in EU} | {"TWN": "China", "HKG": "China", "MAC": "China"}
# China-claimed areas drawn as part of China (author's choice): the base map has no separate area for them, so
# approximate outlines (lon, lat; clockwise, which is what Plotly fills as the inside) are painted over the base
# map in China's colour. They add no data. Taiwan has its own map area and is handled through EXTRA_AREAS.
CLAIMED = {   # each outline reaches well into China's own area so no white seam shows along the shared border
    "Zangnan": [(91.5, 27.8), (91.6, 28.5), (92.5, 28.9), (93.5, 29.4), (94.5, 29.9), (95.5, 30.0), (96.5, 29.8),
                (97.6, 28.8), (97.4, 28.2), (97.2, 27.9), (96.6, 27.7), (95.9, 27.3), (95.2, 27.4),
                (94.3, 27.5), (93.5, 27.0), (92.6, 26.9), (91.9, 27.1), (91.5, 27.8)],
    "Aksai Chin": [(77.8, 35.5), (78.5, 36.2), (79.5, 36.4), (80.8, 36.0), (81.0, 35.0), (80.4, 33.9),
                   (79.5, 34.0), (78.7, 34.3), (78.0, 34.5), (77.8, 35.5)],
}
CLAIMED_GEOJSON = {"type": "FeatureCollection", "features": [
    {"type": "Feature", "id": name, "properties": {},
     "geometry": {"type": "Polygon", "coordinates": [[list(p) for p in outline]]}}
    for name, outline in CLAIMED.items()]}
AREAS = (country[country["iso3"] != ""][["iso3", "country"]].drop_duplicates()
         .pipe(lambda d: pd.concat([d, pd.DataFrame(list(EXTRA_AREAS.items()), columns=["iso3", "country"])]))
         .drop_duplicates("iso3"))

# ---------------- colours ----------------
# selected countries: Okabe-Ito hues (colour-blind safe); a new country takes the first free one
PICK = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
MAX_PICK = len(PICK)
# map bins: one grey-blue ramp, light to dark (ordered data -> lightness); selected countries take their pick colour
BINS = [0, 1e3, 1e4, 1e5, 1e6, np.inf]
BIN_LABELS = ["< 1k", "1k–10k", "10k–100k", "100k–1M", "≥ 1M"]
RAMP = ["#e3e8ee", "#bcc7d3", "#8d9cae", "#5d6f85", "#33445a"]
NO_DATA = "#f4f4f4"
# chip designers: US-designed in blues, China-designed in oranges (same hue families as the US and China picks)
DESIGNER_COLORS = {"Nvidia": "#1f4e79", "AMD": "#4a7fb0", "Google": "#7fa9d1", "Amazon": "#b3cde6",
                   "Huawei": "#b34700", "Cambricon": "#f09a5b"}
DESIGNER_ORDER = list(DESIGNER_COLORS)
INK, GREY, TEXT = "#222222", "#9aa3ad", "#555555"

# export-control milestones (primary sources cited in the report)
EVENTS = [("2022-10-07", "Oct 2022 US export controls"), ("2023-10-17", "Oct 2023 update"),
          ("2024-12-02", "Dec 2024 update")]

# each selected country keeps the colour it got when it was added, until it is removed
DEFAULT = {"countries": ["United States", "China"], "colours": {"United States": PICK[0], "China": PICK[1]},
           "focus": "China", "window": [QUARTERS[0], QUARTERS[-1]], "note": ""}


def fmt(v):
    """Compact H100e numbers: 19.7M, 662k, 950."""
    if v >= 1e6:
        return f"{v / 1e6:.1f}M"
    if v >= 1e3:
        return f"{v / 1e3:.0f}k"
    return f"{v:.0f}"


def colour_of(sel):
    return {c: sel["colours"][c] for c in sel["countries"]}


def base_layout(fig, **kw):
    kw.setdefault("margin", dict(l=8, r=8, t=8, b=8))
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(family="Helvetica, Arial, sans-serif", size=12, color=INK), showlegend=False,
                      hoverlabel=dict(bgcolor="white", font_size=12), **kw)
    return fig


def axis_title(text):
    return dict(text=text, font=dict(size=12, color=TEXT))


def snapshot(quarter):
    """One row per country for the given quarter (cumulative through that quarter)."""
    return country[country["quarter"] == quarter].set_index("country")


# ---------------- V1: map (where; used for selection) ----------------
def v1_figure(sel):
    snap = snapshot(sel["window"][1])
    cols = colour_of(sel)
    areas = AREAS.assign(h100e=AREAS["country"].map(snap["h100e"]).fillna(0))
    areas["bin"] = pd.cut(areas["h100e"], BINS, labels=False, right=False)
    fig = go.Figure()
    # one trace per bin, so each bin has a flat colour (binned colour, not a continuous scale)
    for b, (label, colour) in enumerate(zip(BIN_LABELS, RAMP)):
        d = areas[(areas["bin"] == b) & (areas["h100e"] > 0) & ~areas["country"].isin(cols)]
        fig.add_trace(go.Choropleth(
            locations=d["iso3"], z=[1] * len(d), customdata=d["country"],
            colorscale=[[0, colour], [1, colour]], showscale=False, marker_line=dict(color="white", width=0.4),
            hovertemplate="<b>%{customdata}</b><br>" + label + " H100e<extra></extra>"))
    d = areas[areas["h100e"] <= 0]
    fig.add_trace(go.Choropleth(locations=d["iso3"], z=[1] * len(d), customdata=d["country"],
                                colorscale=[[0, NO_DATA], [1, NO_DATA]], showscale=False,
                                marker_line=dict(color="white", width=0.4),
                                hovertemplate="<b>%{customdata}</b><br>no AI chips recorded<extra></extra>"))
    for c, colour in cols.items():                                   # selected: their pick colour
        d = areas[areas["country"] == c]
        if d.empty:
            continue
        v = snap.loc[c]
        fig.add_trace(go.Choropleth(
            locations=d["iso3"], z=[1] * len(d), customdata=d["country"],
            colorscale=[[0, colour], [1, colour]], showscale=False, marker_line=dict(color="white", width=0.6),
            hovertemplate=f"<b>{c}</b><br>{fmt(v.h100e)} H100e ({fmt(v.h100e_low)}–{fmt(v.h100e_high)})<extra></extra>"))
    # claimed areas: their own map areas (custom GeoJSON) that look, hover and click exactly like China
    cv = snap.loc["China"]
    if "China" in cols:
        china, tip = cols["China"], f"{fmt(cv.h100e)} H100e ({fmt(cv.h100e_low)}–{fmt(cv.h100e_high)})"
    elif cv.h100e > 0:
        b_ = int(areas.loc[areas["country"] == "China", "bin"].iloc[0])
        china, tip = RAMP[b_], f"{BIN_LABELS[b_]} H100e"
    else:
        china, tip = NO_DATA, "no AI chips recorded"
    fig.add_trace(go.Choropleth(
        geojson=CLAIMED_GEOJSON, featureidkey="id", locations=list(CLAIMED), z=[1] * len(CLAIMED),
        customdata=["China"] * len(CLAIMED), colorscale=[[0, china], [1, china]], showscale=False,
        marker_line=dict(color=china, width=2), hovertemplate=f"<b>China</b><br>{tip}<extra></extra>"))
    base_layout(fig, dragmode=False, margin=dict(l=0, r=0, t=0, b=24))
    fig.update_geos(projection_type="natural earth", showframe=False, showcoastlines=False, showcountries=False,
                    showland=True, landcolor=NO_DATA, lataxis_range=[-58, 85], bgcolor="white")
    # binned legend drawn as text swatches under the map
    for i, (label, colour) in enumerate(zip(BIN_LABELS, RAMP)):
        fig.add_annotation(x=0.02 + i * 0.12, y=0, yanchor="top", xref="paper", yref="paper", showarrow=False, xanchor="left",
                           text=f"<span style='color:{colour};font-size:16px'>■</span> {label}", font=dict(size=11, color=TEXT))
    fig.add_annotation(x=0.62, y=0, yanchor="top", xref="paper", yref="paper", showarrow=False, xanchor="left",
                       text="H100e, cumulative; bins at powers of ten", font=dict(size=11, color=TEXT))
    return fig


# ---------------- V2: ranking with uncertainty (how much; the comparison view) ----------------
TOP_N = 15
NAME_COL = 0.2          # share of the V2 width used by the name column


def v2_figure(sel):
    snap = snapshot(sel["window"][1])
    cols = colour_of(sel)
    snap = snap[snap["h100e"] > 0].sort_values("h100e", ascending=False)
    shown = list(snap.index[:TOP_N]) + [c for c in sel["countries"] if c not in snap.index[:TOP_N] and c in snap.index]
    d = snap.loc[shown].iloc[::-1]                                     # largest at the top
    colour = [cols.get(c, GREY) for c in d.index]
    labels = [f"{c} (aggregate)" if c == "European Union" else c for c in d.index]
    fig = go.Figure()
    row_data = np.stack([d.index, d["h100e"].map(fmt), d["h100e_low"].map(fmt), d["h100e_high"].map(fmt)], axis=-1)
    row_tip = "<b>%{customdata[0]}</b><br>%{customdata[1]} H100e<br>90% range %{customdata[2]}–%{customdata[3]}<extra></extra>"
    # invisible full-width bars: the whole row is a click target, in the plot and in the name column
    # (a trace with hoverinfo "skip" cannot be clicked, so the tooltip lives on these bars)
    fig.add_trace(go.Bar(y=labels, x=[d["h100e_high"].max() * 3] * len(d), base=[d["h100e_low"].min() / 3] * len(d),
                         orientation="h", marker_color="rgba(0,0,0,0)", customdata=row_data, hovertemplate=row_tip))
    # names are text inside the figure, not axis tick labels: tick labels cannot be clicked in Plotly
    fig.add_trace(go.Bar(y=labels, x=[1] * len(d), orientation="h", marker_color="rgba(0,0,0,0)", xaxis="x2",
                         customdata=row_data, hovertemplate=row_tip))
    fig.add_trace(go.Scatter(y=labels, x=[0.97] * len(d), mode="text", text=labels, textposition="middle left",
                             textfont=dict(size=12, color=[INK if c == GREY else c for c in colour]),
                             xaxis="x2", hoverinfo="skip"))
    for (c, r), lab, col in zip(d.iterrows(), labels, colour):
        fig.add_trace(go.Scatter(x=[max(r.h100e_low, 1), r.h100e_high], y=[lab, lab], mode="lines",
                                 line=dict(color=col, width=6), opacity=0.35, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=d["h100e"], y=labels, mode="markers", marker=dict(color=colour, size=9),
                             hoverinfo="skip"))
    base_layout(fig, margin=dict(l=8, r=12, t=4, b=40), bargap=0, dragmode=False)
    fig.update_layout(xaxis=dict(domain=[NAME_COL, 1]),
                      xaxis2=dict(domain=[0, NAME_COL], range=[0, 1], visible=False, fixedrange=True))
    fig.layout.xaxis.update(type="log", title=axis_title(f"Cumulative H100e through {sel['window'][1]} "
                                                          "(log scale; bar = 90% range)"),
                            gridcolor="#eeeeee", linecolor=GREY, fixedrange=True)
    fig.update_yaxes(fixedrange=True, showticklabels=False)
    return fig


# ---------------- V3: timeline with uncertainty bands and export-control dates (when) ----------------
LABEL_GAP = 0.075       # minimum gap between V3 end labels, as a share of the plot height


def spread(ends):
    """End labels sorted by height -> same labels, at least LABEL_GAP apart. Labels that would overlap form a group
    centred on the mean of their true heights, so each name moves as little as possible, up or down."""
    groups = []                                            # each group: [list of labels, centre]
    for e in ends:
        groups.append([[e], e[0]])
        while len(groups) > 1:
            (lo, c_lo), (hi, c_hi) = groups[-2], groups[-1]
            if c_lo + (len(lo) - 1) * LABEL_GAP / 2 + LABEL_GAP <= c_hi - (len(hi) - 1) * LABEL_GAP / 2:
                break
            members = lo + hi
            groups[-2:] = [[members, float(np.mean([m[0] for m in members]))]]
    out = []
    for members, centre in groups:
        n = len(members)
        start = min(max(centre - (n - 1) * LABEL_GAP / 2, 0), 1 - (n - 1) * LABEL_GAP)   # keep the group inside the plot
        out += [[start + i * LABEL_GAP] + m[1:] for i, m in enumerate(members)]
    return out


def v3_figure(sel, measure="abs"):
    share = measure == "share"
    cols = colour_of(sel)
    fig = go.Figure()
    lo_q, hi_q = sel["window"]
    if (lo_q, hi_q) != (QUARTERS[0], QUARTERS[-1]):
        fig.add_vrect(x0=q_date(lo_q) - pd.Timedelta(days=45), x1=q_date(hi_q) + pd.Timedelta(days=45),
                      fillcolor="#888888", opacity=0.1, line_width=0)
    sfx = "_share" if share else ""
    # log axis floor: the decade below the smallest value (band included) of any selected country, so nothing is cut off
    picked = country[country["country"].isin(cols) & (country["h100e_low"] > 0)]
    floor = max(0, int(np.floor(np.log10(picked["h100e_low"].min())))) if not picked.empty else 3
    top = 7.6
    if share:                          # fixed top, so label positions can be computed as fractions of the axis
        f = picked[picked["country"] == sel["focus"]]["h100e_high_share"].max()
        top = max(picked["h100e_share"].max(), 0 if np.isnan(f) else f) * 1.08 if not picked.empty else 1
    ends = []                          # (axis fraction, country, colour, date) of each line's right end
    for c, colour in cols.items():
        d = country[country["country"] == c].sort_values("date")
        if not share:
            d = d[d["h100e"] > 0]                                       # log axis: zero cannot be drawn
        if d.empty:
            continue
        y, lo, hi = d[f"h100e{sfx}"], d[f"h100e_low{sfx}"], d[f"h100e_high{sfx}"]
        if not share:
            lo = lo.clip(lower=10 ** floor)
        if c == sel["focus"]:          # one band at a time (the focus country), so bands never pile up
            fig.add_trace(go.Scatter(x=list(d["date"]) + list(d["date"][::-1]), y=list(hi) + list(lo[::-1]),
                                     fill="toself", fillcolor=colour, opacity=0.18, line_width=0, hoverinfo="skip"))
        val = (lambda v: f"{v:.1%}") if share else fmt
        fig.add_trace(go.Scatter(
            x=d["date"], y=y, mode="lines+markers", line=dict(color=colour, width=2.5 if c == sel["focus"] else 1.8),
            marker=dict(size=4, color=colour), customdata=np.stack(
                [d["quarter"], y.map(val), lo.map(val), hi.map(val)], axis=-1),
            hovertemplate=f"<b>{c}</b> %{{customdata[0]}}<br>%{{customdata[1]}}"
                          + (" of world" if share else " H100e") + " (%{customdata[2]}–%{customdata[3]})<extra></extra>"))
        frac = y.iloc[-1] / top if share else (np.log10(y.iloc[-1]) - floor) / (top - floor)
        ends.append([frac, c, colour, d["date"].iloc[-1]])
    for frac, c, colour, x in spread(sorted(ends)):
        fig.add_annotation(x=x, y=frac, yref="y domain", text=f"<b>{c}</b>", xanchor="left", yanchor="middle",
                           showarrow=False, xshift=6, font=dict(color=colour, size=12))
    for day, label in EVENTS:
        fig.add_vline(x=pd.Timestamp(day), line=dict(color=GREY, dash="dash", width=1))
        fig.add_annotation(x=pd.Timestamp(day), y=1, yref="paper", text=label, showarrow=False, xanchor="left",
                           yanchor="top", xshift=3, font=dict(size=10, color=TEXT))
    base_layout(fig, margin=dict(l=60, r=110, t=8, b=40), dragmode="select", selectdirection="h")
    fig.update_xaxes(title=axis_title("Quarter"), linecolor=GREY, fixedrange=True, showgrid=False,
                     range=[q_date(QUARTERS[0]) - pd.Timedelta(days=30), q_date(QUARTERS[-1]) + pd.Timedelta(days=30)])
    if share:
        fig.update_yaxes(title=axis_title("Share of world H100e"), tickformat=".0%", gridcolor="#eeeeee",
                         fixedrange=True, range=[0, top])
    else:
        fig.update_yaxes(type="log", title=axis_title("Cumulative H100e (log)"), gridcolor="#eeeeee", fixedrange=True,
                         range=[floor, top], dtick=1)                   # lower band edges are clipped at the floor
    return fig


# ---------------- V4: chip origin of the focus country (from whom) ----------------
def v4_figure(sel):
    c = sel["focus"]
    d = designer[designer["country"] == c].pivot_table(index="date", columns="designer", values="h100e",
                                                        aggfunc="sum").fillna(0).sort_index()
    tot = country[country["country"] == c].set_index("date").sort_index()
    fig = go.Figure()
    lo_q, hi_q = sel["window"]
    if (lo_q, hi_q) != (QUARTERS[0], QUARTERS[-1]):
        fig.add_vrect(x0=q_date(lo_q) - pd.Timedelta(days=45), x1=q_date(hi_q) + pd.Timedelta(days=45),
                      fillcolor="#888888", opacity=0.1, line_width=0)
    # uncertainty of the country total (Epoch gives ranges only for totals, not per designer)
    fig.add_trace(go.Scatter(x=list(tot.index) + list(tot.index[::-1]),
                             y=list(tot["h100e_high"]) + list(tot["h100e_low"][::-1]),
                             fill="toself", fillcolor="rgba(0,0,0,0)", line=dict(color=INK, width=1, dash="dot"),
                             hoverinfo="skip"))
    present = [g for g in DESIGNER_ORDER if g in d.columns and d[g].max() > 0]
    for g in present:
        fig.add_trace(go.Scatter(x=d.index, y=d[g], stackgroup="one", mode="lines", line=dict(width=0.5, color="white"),
                                 fillcolor=DESIGNER_COLORS[g], name=g,
                                 customdata=[DATE_Q[t] for t in d.index],
                                 hovertemplate=f"<b>{g}</b> %{{customdata}}: %{{y:,.0f}} H100e<extra></extra>"))
    # direct labels at the right end, in stacking order
    if present:
        last = d[present].iloc[-1]
        cum = last.cumsum()
        total = last.sum()
        for g in present:
            share = last[g] / total if total else 0
            if share >= 0.03:
                fig.add_annotation(x=d.index[-1], y=cum[g] - last[g] / 2, text=f"{g} {share:.0%}", xanchor="left",
                                   showarrow=False, xshift=6, font=dict(color=DESIGNER_COLORS[g], size=12))
    if not tot.empty:
        fig.add_annotation(x=tot.index[-1], y=tot["h100e_high"].iloc[-1], text="90% range of total", xanchor="right",
                           yanchor="bottom", showarrow=False, font=dict(size=10, color=TEXT))
    base_layout(fig, margin=dict(l=60, r=110, t=8, b=40), dragmode=False)
    fig.update_xaxes(title=axis_title("Quarter"), linecolor=GREY, fixedrange=True, showgrid=False,
                     tickformat="%Y", dtick="M12")
    fig.update_yaxes(title=axis_title("Cumulative H100e"), gridcolor="#eeeeee", fixedrange=True, rangemode="tozero")
    return fig


# ---------------- layout ----------------
def view(title, graph_id, hint, size, controls=None):
    return html.Div(className=f"frame {size}", children=[
        html.Div(className="frame-title", children=[html.Span(title, id=f"{graph_id}-title"), controls]),
        html.Div(hint, className="frame-hint"),
        dcc.Graph(id=graph_id, className="graph", config={"displayModeBar": False}, responsive=True)])


app = Dash(__name__, title="Where do the world's AI chips go?")
server = app.server
app.layout = html.Div(className="page", children=[
    dcc.Store(id="sel", data=DEFAULT),
    html.Div(className="header", children=[
        html.Div([html.H1("Where do the world's AI chips go? Global AI compute by country, 2022–2026"),
                  html.Div(id="status", className="status"),
                  html.Div(id="picks", className="picks")]),
        html.Button("Reset", id="reset", className="reset")]),
    html.Div(className="grid", children=[
        view("V1  Where: AI compute by country", "v1",
             ["Click a country to add or remove it · hover for its value", html.Br(),
              "The EU is one importer, so all member states share its colour"], "narrow"),
        view("V2  How much: ranking with uncertainty", "v2",
             ["Click a row or name to add or remove a country · cumulative through the window's last quarter · log scale",
              html.Br(),
              "Chips kept after declared re-exports, not an inventory of installed chips; "
              "some may still be in transit or leave undeclared (Epoch AI)"], "wide"),
        view("V3  When: cumulative compute of selected countries", "v3",
             ["Drag across quarters to set the time window · the band is the focus country's 90% range "
              "(5th–95th percentile)", html.Br(),
              "Log scale because countries differ by orders of magnitude; Share of world gives a linear view"],
             "wide", dcc.RadioItems(id="measure", className="measure", inline=True, value="abs",
                                    options=[{"label": "H100e", "value": "abs"},
                                             {"label": "Share of world", "value": "share"}])),
        view("V4  From whom: chip designers behind one country's compute", "v4",
             "Shows the most recently clicked country · dotted lines bound the total's 90% range", "narrow"),
    ]),
    html.Div(className="footer", children=[
        "Data: Epoch AI, AI Chip Imports (estimates from customs and production records). "
        "H100e = compute relative to one Nvidia H100. "
        "Ranges are 90% ranges (5th–95th percentile)."]),
])


def toggle(sel, c):
    sel = dict(sel, note="")
    chosen, colours = list(sel["countries"]), dict(sel["colours"])
    if c in chosen:
        chosen.remove(c)
        colours.pop(c)
        if sel["focus"] == c:
            sel["focus"] = chosen[-1] if chosen else c
    elif len(chosen) >= MAX_PICK:
        return dict(sel, note=f"Up to {MAX_PICK} countries: remove one before adding {c}")
    else:
        chosen.append(c)
        colours[c] = next(p for p in PICK if p not in colours.values())
        sel["focus"] = c
    sel["countries"], sel["colours"] = chosen, colours
    return sel


def apply_event(sel, trigger, value):
    """New selection after one user action. trigger is the component property that changed."""
    if trigger == "reset.n_clicks":
        return dict(DEFAULT)
    if trigger == "v1.clickData" and value:
        c = value["points"][0].get("customdata")
        if c in set(country["country"]):
            return toggle(sel, c)
    if trigger == "v2.clickData" and value:
        c = value["points"][0].get("customdata")
        if isinstance(c, list):
            c = c[0]
        if c in set(country["country"]):
            return toggle(sel, c)
    if trigger == "chip.n_clicks" and value:
        return toggle(sel, ctx.triggered_id["country"])
    if trigger == "v3.selectedData":
        r = (value or {}).get("range", {}).get("x")
        if r:
            lo, hi = pd.Timestamp(r[0]), pd.Timestamp(r[1])
            qs = [q for q in QUARTERS if lo <= q_date(q) <= hi]
            if qs:
                return dict(sel, window=[qs[0], qs[-1]])
    return sel


@app.callback(Output("sel", "data"),
              Input("v1", "clickData"), Input("v2", "clickData"), Input("v3", "selectedData"),
              Input("reset", "n_clicks"), Input({"type": "chip", "country": ALL}, "n_clicks"),
              State("sel", "data"), prevent_initial_call=True)
def update_selection(v1_click, v2_click, v3_box, _reset, _chips, sel):
    tid = ctx.triggered_id
    trigger = f"{tid['type'] if isinstance(tid, dict) else tid}.{ctx.triggered[0]['prop_id'].split('.')[-1]}"
    if trigger == "chip.n_clicks" and not ctx.triggered[0]["value"]:
        return no_update                     # chips were just redrawn, not clicked
    value = {"v1.clickData": v1_click, "v2.clickData": v2_click, "v3.selectedData": v3_box,
             "chip.n_clicks": ctx.triggered[0]["value"]}.get(trigger)
    return apply_event(sel, trigger, value)


@app.callback(Output("picks", "children"), Input("sel", "data"))
def picks(sel):
    """Selected countries as tags with a remove button, so removing never depends on hitting the map again."""
    tags = [html.Button([html.Span("●", style={"color": sel["colours"][c]}), f" {c} ", html.B("×")],
                        id={"type": "chip", "country": c}, className="chip", title=f"Remove {c}")
            for c in sel["countries"]]
    count = html.Span(f"{len(sel['countries'])}/{MAX_PICK} selected", className="count")
    return [count, *tags] + ([html.Span(sel["note"], className="note")] if sel.get("note") else [])


def describe(sel):
    snap = snapshot(sel["window"][1])
    world = snap["h100e"].sum()
    def part(c):
        r = snap.loc[c, ["h100e", "h100e_low", "h100e_high"]] / world
        if r.h100e < 0.005:
            return f"{c} <1%"
        return f"{c} {r.h100e:.0%} ({r.h100e_low * 100:.0f}–{r.h100e_high:.0%})"
    parts = [part(c) for c in sel["countries"] if c in snap.index]
    window = f"{sel['window'][0]}–{sel['window'][1]}"
    share = " · ".join(parts) if parts else "no country selected"
    return f"World: {fmt(world)} H100e through {sel['window'][1]} · share of world: {share} · window {window}"


@app.callback(Output("v1", "figure"), Output("v2", "figure"), Output("v3", "figure"), Output("v4", "figure"),
              Output("v4-title", "children"), Output("status", "children"), Input("sel", "data"),
              Input("measure", "value"))
def redraw(sel, measure):
    return (v1_figure(sel), v2_figure(sel), v3_figure(sel, measure), v4_figure(sel),
            f"V4  From whom: chip designers behind {sel['focus']}'s compute", describe(sel))


if __name__ == "__main__":
    app.run(debug=False)
