import json
from html import escape
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Solar Bench - India Generation Lab", page_icon="☀️", layout="wide",
                   initial_sidebar_state="expanded")

BASE = Path(__file__).resolve().parent
DATA = BASE / "dataset" / "processed" / "solar_daily_clean.csv"
GRAPHS, PRED, MET = BASE / "outputs" / "graphs", BASE / "outputs" / "predictions", BASE / "outputs" / "metrics"
ARIMA_ORDER = (1, 1, 3)  # chosen in Phase 5 (with drift)
TITLE = "Solar Power Generation Forecasting and Seasonal Analysis in India using ARIMA, SARIMA and LSTM"

INK, CREAM, YELLOW, LIME, BLUE, ORANGE = "#111111", "#EFECE3", "#FFE01B", "#CDEA68", "#2B4BFF", "#FF6B3D"

# ---------------------------------------------------------------- styling
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&display=swap');
:root{--ink:#111;--cream:#EFECE3;--paper:#FAF8F3;--yellow:#FFE01B;--lime:#CDEA68;--blue:#2B4BFF;--orange:#FF6B3D;}
html,body,[data-testid="stApp"]{background:var(--cream);color:var(--ink);}
html,body,[data-testid="stApp"],[data-testid="stApp"] *,button,input,select,textarea{font-family:'Space Grotesk',sans-serif!important;}
[data-testid="stApp"] [data-testid="stIconMaterial"],[data-testid="stApp"] span[class*="material-symbols"]{font-family:'Material Symbols Rounded','Material Icons'!important;}
[data-testid="stHeader"]{background:transparent!important;}
[data-testid="stToolbarActions"],[data-testid="stDecoration"],[data-testid="stStatusWidget"],[data-testid="stAppDeployButton"],footer,#MainMenu{display:none!important;}
[data-testid="stExpandSidebarButton"],[data-testid="stSidebarCollapsedControl"]{position:fixed!important;top:14px;left:14px;z-index:1000003;display:flex!important;visibility:visible!important;opacity:1!important;}
[data-testid="stExpandSidebarButton"],[data-testid="stSidebarCollapsedControl"] button,[data-testid="stSidebarCollapseButton"] button,button[kind="headerNoPadding"]{background:var(--yellow)!important;border:2px solid var(--ink)!important;border-radius:12px!important;box-shadow:3px 3px 0 var(--ink);width:40px;height:40px;display:inline-flex;align-items:center;justify-content:center;}
[data-testid="stExpandSidebarButton"] *,[data-testid="stSidebarCollapsedControl"] *,[data-testid="stSidebarCollapseButton"] *{color:var(--ink)!important;fill:var(--ink)!important;}
.rk{display:grid;grid-template-columns:120px 1fr 56px;align-items:center;gap:.7rem;margin:.4rem 0;font-size:.82rem;}
.rk .rn.me{font-weight:700;} .rk b{text-align:right;}
.rb{display:block;height:12px;background:#E7E2D3;border:1.5px solid var(--ink);border-radius:99px;overflow:hidden;}
.rb i{display:block;height:100%;}
.gloss{font-size:.75rem;line-height:1.4;padding:.9rem 1.1rem;}
.gloss dl{margin:.5rem 0 0;} .gloss dt{font-weight:700;font-size:.78rem;margin-top:.45rem;} .gloss dd{margin:.05rem 0 0;color:#444;}
.block-container{max-width:1240px;padding:1rem 2.2rem 3rem;}
h1,h2,h3{font-family:'Space Grotesk',sans-serif;letter-spacing:-.02em;color:var(--ink);}
.mono{font-family:'JetBrains Mono',monospace;font-size:.68rem;letter-spacing:.14em;text-transform:uppercase;}

/* sidebar */
:root{color-scheme:light;}
section[data-testid="stSidebar"]{background:#E5DFCC!important;border-right:2px solid var(--ink);}
section[data-testid="stSidebar"][aria-expanded="true"]{min-width:270px!important;max-width:270px!important;width:270px!important;}
section[data-testid="stSidebar"] *{color:var(--ink);}
.fieldnote,.fieldnote *{color:#fff!important;}
.brand .mono{color:#555!important;}
[data-testid="stWidgetLabel"] p,[data-testid="stWidgetLabel"] label{color:var(--ink)!important;}
div[data-baseweb="select"] *,div[data-baseweb="select"] input{color:var(--ink)!important;background-color:transparent!important;}
div[data-baseweb="select"]>div{background-color:var(--cream)!important;}
div[data-baseweb="popover"] ul,div[data-baseweb="popover"] li{background:var(--paper)!important;color:var(--ink)!important;}
.hero{margin-bottom:1.2rem;}
section[data-testid="stSidebar"] .block-container,section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{padding-top:1rem;}
.brand{display:flex;gap:.7rem;align-items:center;margin:.2rem 0 1.4rem;}
.logo{width:42px;height:42px;border-radius:50%;background:var(--yellow);border:2px solid var(--ink);box-shadow:3px 3px 0 var(--ink);display:flex;align-items:center;justify-content:center;font-size:1.3rem;}
.brand b{font-family:'Space Grotesk';font-size:.95rem;}
.brand .mono{font-size:.55rem;opacity:.6;}
section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"]{gap:.35rem;}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label{width:100%;padding:.6rem .8rem;border-radius:12px;border:2px solid transparent;cursor:pointer;}
section[data-testid="stSidebar"] div[data-testid="stRadio"]>[data-testid="stWidgetLabel"]{display:none!important;}
section[data-testid="stSidebar"] div[role="radiogroup"] label{display:flex!important;align-items:center;}
section[data-testid="stSidebar"] div[role="radiogroup"] label>*:not(:has(p)):not(p){display:none!important;}
section[data-testid="stSidebar"] div[role="radiogroup"] label::before{content:"";flex:none;width:20px;height:20px;margin-right:.75rem;background-repeat:no-repeat;background-position:center;background-size:contain;}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label p{font-weight:500;font-size:.95rem;color:#444;}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked){background:var(--yellow);border:2px solid var(--ink);box-shadow:3px 3px 0 var(--ink);}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) p{color:var(--ink);font-weight:700;}
.fieldnote{margin-top:1.6rem;background:var(--blue);color:#fff;border:2px solid var(--ink);border-radius:16px;box-shadow:3px 3px 0 var(--ink);padding:1rem 1.1rem;}
.fieldnote p{font-family:'Space Grotesk';font-weight:700;font-size:1.05rem;line-height:1.25;margin:.8rem 0 0;color:#fff;}

/* top strip + headers */
.topbar{display:flex;justify-content:flex-end;gap:.8rem;align-items:center;margin-bottom:.6rem;}
.pill{display:inline-block;border:1.5px solid var(--ink);border-radius:999px;padding:.12rem .65rem;font-family:'JetBrains Mono';font-size:.68rem;background:#fff;white-space:nowrap;}
.pill.lime{background:var(--lime);} .pill.yellow{background:var(--yellow);} .pill.orange{background:var(--orange);color:#fff;} .pill.blue{background:var(--blue);color:#fff;}
.eyebrow{color:var(--blue);font-weight:700;margin:.4rem 0 .3rem;}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:var(--orange);margin-right:.5rem;}
.hrow{display:flex;justify-content:space-between;align-items:flex-end;gap:1rem;}
.hrow h1{font-size:3rem;font-weight:700;margin:0;line-height:1.02;padding:0;}
.lede{color:#555;font-size:1.05rem;max-width:760px;margin:.7rem 0 0;line-height:1.55;}
.rule{border:0;border-top:1.5px solid var(--ink);margin:1.2rem 0 1.4rem;}
.hero h1{font-size:4.2rem;font-weight:700;line-height:.98;margin:.4rem 0 1rem;padding:0;}

/* cards */
.card{background:var(--paper);border:2px solid var(--ink);border-radius:18px;box-shadow:5px 5px 0 var(--ink);padding:1.1rem 1.3rem;margin:0 5px 1.1rem 0;}
.card.yellow{background:var(--yellow);} .card.lime{background:var(--lime);} .card.white{background:#fff;}
.card.blue{background:var(--blue);color:#fff;} .card.orange{background:var(--orange);color:#fff;}
.card.blue h3,.card.orange h3,.card.blue p,.card.orange p{color:#fff;}
.card h3{font-size:1.35rem;margin:.2rem 0 .5rem;font-weight:700;}
.card p{margin:.3rem 0;line-height:1.5;font-size:.95rem;}
.card .big{font-family:'Space Grotesk';font-weight:700;font-size:2.8rem;line-height:1.1;margin:.4rem 0;}
.card .big span{font-size:1.1rem;font-weight:500;color:#555;}
.grid4{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;}
.split{display:grid;grid-template-columns:1.6fr 1fr;gap:1.2rem;}
.tri{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;border-top:1.5px solid var(--ink);margin-top:.8rem;padding-top:.8rem;}
.tri b{font-family:'Space Grotesk';font-size:1.3rem;}
.two{display:grid;grid-template-columns:1fr 1fr;gap:1.2rem;}
.kpi .val{font-family:'Space Grotesk';font-weight:700;font-size:2.2rem;margin:.8rem 0 .2rem;line-height:1.1;}
.kpi .sub{font-size:.78rem;opacity:.85;} .kpi .ic{font-size:1rem;margin-top:.3rem;}
.card.white .kpi, .card.white.kpi{background:#fff;}
.sep{border-top:1.5px solid var(--ink);margin:.8rem 0;}

/* bordered containers as cards */
[data-testid="stVerticalBlockBorderWrapper"]{background:var(--paper);border:2px solid var(--ink)!important;border-radius:18px!important;box-shadow:5px 5px 0 var(--ink);padding:.5rem .8rem .3rem;margin-bottom:1.1rem;}
.ctitle{font-family:'Space Grotesk';font-weight:700;font-size:1.4rem;margin:0;}
.csub{color:#555;font-size:.88rem;margin:.15rem 0 .5rem;}

/* tables */
.tw{background:var(--paper);border:2px solid var(--ink);border-radius:18px;box-shadow:5px 5px 0 var(--ink);overflow:hidden;margin:0 5px 1.1rem 0;}
.tw .scroll{overflow-x:auto;}
table.bt{width:100%;border-collapse:collapse;font-size:.88rem;}
table.bt th{background:var(--yellow);font-family:'JetBrains Mono';font-size:.68rem;letter-spacing:.12em;text-transform:uppercase;text-align:left;padding:.7rem 1rem;border-bottom:2px solid var(--ink);}
table.bt td{padding:.65rem 1rem;border-bottom:1.5px solid var(--ink);font-family:'JetBrains Mono';font-size:.82rem;}
table.bt tr:last-child td{border-bottom:0;}
table.bt td:first-child{font-weight:700;}

/* widgets */
.stButton>button,.stDownloadButton>button{border:2px solid var(--ink);border-radius:999px;background:#fff;color:var(--ink);font-weight:700;padding:.5rem 1.2rem;box-shadow:3px 3px 0 var(--ink);}
.stButton>button:hover,.stDownloadButton>button:hover{background:var(--cream);border-color:var(--ink);color:var(--ink);}
.stButton>button[kind="primary"],button[data-testid="stBaseButton-primary"]{background:var(--yellow);color:var(--ink);border:2px solid var(--ink);}
button[data-testid="stBaseButton-secondary"]{background:#fff;color:var(--ink);}
div[data-baseweb="select"]>div{background:var(--cream)!important;border:2px solid var(--ink)!important;border-radius:12px!important;}
[data-testid="stWidgetLabel"] p{font-family:'JetBrains Mono';font-size:.68rem;letter-spacing:.12em;text-transform:uppercase;font-weight:700;}
section.main div[data-testid="stRadio"] div[role="radiogroup"][aria-orientation="horizontal"],[data-testid="stMain"] div[data-testid="stRadio"] div[role="radiogroup"]{gap:.5rem;}
[data-testid="stMain"] div[data-testid="stRadio"] label{border:2px solid var(--ink);border-radius:999px;background:#fff;padding:.25rem 1rem;cursor:pointer;margin:0;}
[data-testid="stMain"] div[role="radiogroup"] label>*:not(:has(p)):not(p){display:none!important;}
[data-testid="stMain"] div[data-testid="stRadio"] label p{font-family:'JetBrains Mono';font-size:.75rem;letter-spacing:.1em;text-transform:uppercase;font-weight:700;}
[data-testid="stMain"] div[data-testid="stRadio"] label:has(input:checked){background:var(--yellow);}
[data-testid="stAlert"]{border:2px solid var(--ink);border-radius:14px;}
.foot{display:flex;justify-content:space-between;gap:1rem;border-top:1.5px solid var(--ink);margin-top:2rem;padding-top:.8rem;opacity:.7;}
.foot .mono{font-size:.6rem;}
"""


# ---------------------------------------------------------------- helpers
@st.cache_data
def load_data():
    df = pd.read_csv(DATA, index_col=0, parse_dates=True)
    if "Month" not in df.columns:
        df["Month"] = df.index.month
    if "Year" not in df.columns:
        df["Year"] = df.index.year
    if "CUF" in df.columns:
        df["CUF_pct"] = df["CUF"] * 100 if df["CUF"].max() <= 1.5 else df["CUF"]
    return df


def cap_col(df):
    for c in df.columns:
        if "capacity" in c.lower():
            return c
    return None


def read_csv(path, **kw):
    return pd.read_csv(path, **kw) if Path(path).exists() else None


def read_json(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def metric_table(d):
    rows = {k: v for k, v in (d or {}).items() if isinstance(v, dict)}
    return pd.DataFrame(rows).T if rows else None


def pick_row(m):
    """Choose the headline test row from a metrics json."""
    t = metric_table(m)
    if t is None or t.empty:
        return None
    for k in t.index:
        if any(s in str(k).lower() for s in ("test", "one_step", "one-step")):
            return t.loc[k]
    return t.iloc[0]


def num(row, key):
    try:
        for c in row.index:
            if str(c).upper() == key:
                return float(row[c])
    except Exception:
        pass
    return None


def f2(v):
    return "n/a" if v is None else f"{v:,.2f}"


def pct(v):
    if v is None:
        return "n/a"
    return f"{v * 100 if abs(v) < 1 else v:.2f}%"


def window_of(path):
    d = read_csv(path, index_col=0, parse_dates=True)
    if d is None or len(d) == 0:
        return "test"
    a, b = d.index.min().year, d.index.max().year
    return str(a) if a == b else f"{a}-{b}"


def best_daily():
    d = read_csv(MET / "comparison_daily_one_step.csv", index_col=0)
    if d is None or "MAE" not in d.columns:
        return None, None, d
    ok = d.drop(index=[i for i in d.index if "naive" in str(i).lower()])
    if ok.empty:
        return None, None, d
    n = ok["MAE"].idxmin()
    return n, float(ok.loc[n, "MAE"]), d


def count_files():
    return sum(len(list(p.glob("*"))) for p in (GRAPHS, PRED, MET) if p.exists())


def md(html):
    st.markdown(html, unsafe_allow_html=True)


def head(num_, label, title, sub, pill=None, dot=False):
    p = f'<span class="pill yellow">{pill}</span>' if pill else ""
    d = '<i class="dot"></i>' if dot else ""
    md(f'<div class="eyebrow mono">{d}{num_} / {label}</div><div class="hrow"><div><h1>{title}</h1>'
       f'<p class="lede">{sub}</p></div>{p}</div><hr class="rule">')


def kpi(label, val, sub, cls, icon=""):
    return (f'<div class="card kpi {cls}"><div class="mono">{label}</div><div class="ic">{icon}</div>'
            f'<div class="val">{val}</div><div class="sub">{sub}</div></div>')


def html_table(df, index=True, badge_col=None):
    cols = ([df.index.name or ""] if index else []) + [str(c) for c in df.columns]
    h = "".join(f"<th>{escape(c)}</th>" for c in cols)
    rows = ""
    for idx, r in df.iterrows():
        cells = [escape(str(idx))] if index else []
        for c, v in r.items():
            if isinstance(v, float):
                v = f"{v:,.2f}"
            s = escape(str(v))
            if c == badge_col:
                cls = {"above trend": "lime", "below trend": "orange"}.get(str(v), "")
                s = f'<span class="pill {cls}">{s}</span>'
            cells.append(s)
        rows += "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
    md(f'<div class="tw"><div class="scroll"><table class="bt"><thead><tr>{h}</tr></thead><tbody>{rows}</tbody></table></div></div>')


def card_head(title, sub=None, pill=None):
    p = f' <span class="pill">{pill}</span>' if pill else ""
    md(f'<p class="ctitle">{title}</p>' + (f'<p class="csub">{sub}{p}</p>' if sub else ""))


def style(fig, h=360):
    fig.update_layout(height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Space Grotesk, sans-serif", size=12, color=INK),
                      margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.12, x=0), colorway=[BLUE, ORANGE, "#1f9d55", "#a855f7"])
    fig.update_xaxes(showgrid=False, linecolor=INK)
    fig.update_yaxes(gridcolor="rgba(0,0,0,.12)", griddash="dot", zeroline=False)
    return fig


def bar_style(fig, h=320):
    style(fig, h)
    fig.update_layout(hovermode="closest")
    fig.update_traces(marker_line_color=INK, marker_line_width=2, marker_color=BLUE)
    return fig


def signal_fig(x, y, roll):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, name="Daily", line=dict(color=BLUE, width=2.5), fill="tozeroy",
                             fillcolor="rgba(43,75,255,.08)"))
    fig.add_trace(go.Scatter(x=x, y=roll, name="Rolling mean", line=dict(color=ORANGE, width=2, dash="dot")))
    return style(fig)


def img(name, caption=None):
    p = GRAPHS / name
    if p.exists():
        st.image(str(p), caption=caption)
    else:
        st.info(f"Graph not found: outputs/graphs/{name} (run the matching script first).")


def need(df, msg):
    if df is None:
        st.warning(msg)
        return False
    return True


def goto(page):
    st.session_state.nav = page


def rank_html(df, is_me, title):
    """Small CSS bar list: this model's MAE against the other models on the same test set."""
    if df is None or "MAE" not in df.columns:
        return ""
    d = df["MAE"].dropna().sort_values()
    if d.empty:
        return ""
    mx = float(d.max()) or 1.0
    rows = ""
    for name, v in d.items():
        me = is_me(str(name))
        rows += (f'<div class="rk"><span class="rn{" me" if me else ""}">{escape(str(name))}</span>'
                 f'<span class="rb"><i style="width:{float(v) / mx * 100:.0f}%;background:{BLUE if me else "#bdb8a6"}"></i></span>'
                 f'<b>{float(v):.2f}</b></div>')
    return f'<div class="sep"></div><div class="mono" style="margin-bottom:.4rem">{title}</div>{rows}'


def err_html(path, col=None, unit_label="Days scored"):
    """Bias, largest miss and number of test points from a predictions file."""
    d = read_csv(path, index_col=0, parse_dates=True)
    if d is None:
        return ""
    try:
        low = {c.lower(): c for c in d.columns}
        a = d[low["actual"]]
        pc = col if col in d.columns else [c for c in d.columns if c != low["actual"]][0]
        e = (d[pc] - a).dropna()
        worst = e.abs().idxmax()
        wd = f"{worst:%d %b %Y}" if hasattr(worst, "strftime") else str(worst)
        return ('<div class="sep"></div><div class="tri">'
                f'<div><div class="mono">Bias (avg error)</div><b>{e.mean():+.2f}</b></div>'
                f'<div><div class="mono">Largest miss</div><b>{abs(e[worst]):.2f}</b><div class="csub" style="margin:0">{wd}</div></div>'
                f'<div><div class="mono">{unit_label}</div><b>{len(e)}</b></div></div>'
                '<p class="csub" style="margin:.5rem 0 0">Bias above zero means the model over-predicts on average.</p>')
    except Exception:
        return ""


def card_extra(kind, is_me, err_path, err_col=None):
    monthly = kind == "monthly"
    src = read_csv(MET / ("comparison_monthly_fair.csv" if monthly else "comparison_daily_one_step.csv"), index_col=0)
    title = "MAE vs other models (monthly, like-for-like)" if monthly else "MAE vs other models (daily, same test days)"
    return rank_html(src, is_me, title) + err_html(err_path, err_col, "Months scored" if monthly else "Days scored")


def result_panel(mae, rmse, mape, window, q="", a="", foot="", tag="Good to know", unit="MU/day", extra=""):
    md(f'<div class="split"><div class="card"><div class="mono">Test MAE / same test period</div>'
       f'<div class="big">{f2(mae)} <span>{unit}</span></div>'
       f'<div class="tri"><div><div class="mono">RMSE</div><b>{f2(rmse)}</b></div>'
       f'<div><div class="mono">MAPE</div><b>{pct(mape)}</b></div>'
       f'<div><div class="mono">Test window</div><b>{window}</b></div></div>{extra}</div>'
       f'<div class="card orange"><div class="mono">{escape(tag)}</div><h3>{escape(q)}</h3>'
       f'<p>{a}</p>'
       f'<div class="sep"></div><div class="mono">{escape(foot)}</div></div></div>')


def actual_vs_pred(path, cols, title, sub, tag):
    d = read_csv(path, index_col=0, parse_dates=True)
    with st.container(border=True):
        card_head(title, sub, tag)
        if not need(d, f"Predictions file not found: {Path(path).name}"):
            return
        fig = go.Figure()
        for c in cols:
            if c in d.columns:
                fig.add_trace(go.Scatter(x=d.index, y=d[c], name=c, line=dict(width=2.2, dash="dot" if c != cols[0] else "solid")))
        fig.update_layout(yaxis_title="MU/day")
        st.plotly_chart(style(fig, 380), use_container_width=True)


# ---------------------------------------------------------------- notes shown beside the scores
NOTE_ARIMA = dict(
    tag="Reading the score", q="How should I read this ARIMA score?",
    a="MAE is the average miss in MU/day and MAPE is the same miss as a share of actual output. ARIMA(1, 1, 3) predicts from "
      "yesterday's value and its recent errors; differencing once (d = 1) removes the upward trend and the drift term lets the "
      "forecast keep climbing. It sees past generation only, so a sudden cloudy spell is a surprise it cannot anticipate.",
    foot="Refit on train + validation · scored on unseen test days")
NOTE_SARIMA = dict(
    tag="Why monthly?", q="Why monthly data, and why can't I compare this MAE with ARIMA's?",
    a="Daily solar output repeats yearly (s = 365), which is too heavy for SARIMA, so this model works on monthly averages with a "
      "12-month season. The seasonal terms learn the yearly rhythm (for example monsoon cloud cover against clearer dry months) "
      "while the normal terms follow the trend. Errors here are monthly averages, so they are not comparable with the daily ARIMA "
      "and LSTM errors. With only about 63 months of history, treat long forecasts as indicative.",
    foot="Monthly mean MU/day · seasonal period 12")


def lstm_note(cuf):
    if cuf:
        return dict(tag="Why CUF helps", q="Why model CUF instead of raw Total?",
                    a="CUF (Total × 1000 / 24 / Capacity_MW) removes capacity growth, so the network sees values in a stable range "
                      "and learns how well the fleet performs through the seasons. Forecasts are scored in MU/day like the other "
                      "models, and for future dates installed capacity is held at its last known value.",
                    foot="Capacity-normalised · scored in MU/day")
    df = load_data()
    c = cap_col(df)
    g = df[c].dropna() if c else None
    grow = f" (about {g.iloc[-1] / g.iloc[0]:.1f}× over this dataset)" if g is not None and len(g) else ""
    return dict(tag="Why the raw variant lags", q="Why does the raw-Total LSTM under-predict?",
                a=f"Total generation grows with installed capacity{grow}, so test-period values sit above anything seen in training. "
                  "An LSTM cannot extrapolate outside the range it was trained on, so its predictions get pulled back towards older, "
                  "lower levels. That is a modelling limit, not noise in the data.",
                foot="Switch to the CUF variant to compare")


# ---------------------------------------------------------------- pages
def overview():
    df = load_data()
    cc = cap_col(df)
    n = len(df)
    last = float(df["Total"].iloc[-1])
    vs7 = last / float(df["Total"].iloc[-7:].mean()) - 1
    cuf = float(df["CUF_pct"].iloc[-1]) if "CUF_pct" in df else None
    bn, bmae, _ = best_daily()

    left, right = st.columns([1.5, 1])
    with left:
        md('<div class="hero"><div class="eyebrow mono"><i class="dot"></i>Seasonal analysis of India\'s daily solar generation</div>'
           '<h1>Solar power forecasting.</h1>'
           '<p class="lede">A workspace for exploring daily solar generation in India, separating installed-capacity growth '
           'from operating quality, and comparing ARIMA, SARIMA and LSTM on one chronological test period.</p></div>')
        b1, b2, b3, _ = st.columns([1.05, 1.15, 1.3, 0.2])
        b1.button("Explore the signal ↗", type="primary", on_click=goto, args=("EDA lab",))
        b2.button("Open forecast bench", on_click=goto, args=("Forecast",))
        b3.button("See the full comparison ↗", on_click=goto, args=("Compare",))
    with right:
        md('<div class="card blue" style="margin-top:1.4rem"><div class="mono">Bench note / 01 &nbsp; <span class="pill" '
           'style="color:#fff;background:transparent;border-color:#fff">read before modelling</span></div>'
           '<h3 style="margin-top:1.4rem;font-size:1.45rem;line-height:1.25">ARIMA, SARIMA and LSTM, compared fairly.</h3>'
           f'<p style="font-size:.9rem;line-height:1.5">India\'s daily solar generation ({df.index.min():%b %Y} to {df.index.max():%b %Y}, POSOCO data) '
           'is forecast three ways and scored on one chronological test period. CUF separates installed-capacity growth '
           'from how well the fleet actually performed.</p><div class="sep" style="border-color:#6f86ff"></div>'
           '<div class="mono" style="opacity:.8">Target: Total · Companion: Capacity_MW</div></div>')

    md('<div class="grid4">'
       + kpi("Observed days", f"{n:,}", f"{df.index.min():%b %Y} — {df.index.max():%b %Y}", "yellow", "◫")
       + kpi("Latest daily total", f"{last:,.1f} MU", f"{vs7:+.1%} vs 7-day mean", "lime", "☀")
       + kpi("Latest CUF", f"{cuf:.1f}%" if cuf is not None else "n/a", "Capacity-normalised", "blue", "◔")
       + kpi("Best test MAE", f2(bmae), f"{bn or 'run model_comparison.py'} / MU per day", "orange", "↗")
       + "</div>")

    c1, c2 = st.columns([2, 1])
    with c1, st.container(border=True):
        card_head("A steady climb, with weather in the margins", "Last 90 days of daily total with a 30-day rolling signal.", "90 points · 30D lens")
        tail = df["Total"].iloc[-90:]
        st.plotly_chart(signal_fig(tail.index, tail.values, df["Total"].rolling(30).mean().iloc[-90:].values),
                        use_container_width=True)
    with c2:
        md(f'<div class="card lime"><div class="mono">Measured winner</div><h3 style="font-size:1.7rem">{escape(str(bn or "—"))} keeps the edge</h3>'
           f'<div class="big" style="font-size:3.4rem">{f2(bmae)}</div><p class="mono">MAE · MU / day &nbsp; <span class="pill">lowest error</span></p>'
           f'<div class="sep"></div></div>')
        md('<div class="card white gloss"><div class="mono">Quick glossary</div><dl>'
           '<dt>MU</dt><dd>Million units of electricity. 1 MU = 1 million kWh = 1 GWh. Daily solar output is reported in MU/day.</dd>'
           '<dt>MW</dt><dd>Megawatt, a power rating. Installed capacity (MW) is the most the fleet could produce at any moment.</dd>'
           '<dt>CUF</dt><dd>Capacity utilisation factor: Total × 1000 / 24 / Capacity_MW, the share of possible output actually delivered.</dd>'
           '<dt>MAE · RMSE · MAPE</dt><dd>Average miss in MU/day · the same but punishing big misses more · average miss as a percentage.</dd>'
           '<dt>Chronological split</dt><dd>Train on the past, test on later days, so no model peeks at the future.</dd></dl></div>')
    if cc:
        g = df[cc].dropna()
        md(f'<p class="csub">Installed capacity grew {g.iloc[-1] / g.iloc[0]:.1f}× over this window.</p>')


def dataset():
    df = load_data()
    cc = cap_col(df)
    head("01", "Data drawer", "Dataset analysis",
         "A quick inspection pass before any model gets a vote. Daily all-India Total, companion capacity, and capacity utilisation factor.")
    md('<div class="grid4">'
       + kpi("Rows", f"{len(df):,}", "observations", "white")
       + kpi("Columns", f"{df.shape[1]:02d}", "incl. calendar fields", "white")
       + kpi("Start", f"{df.index.min():%Y-%m-%d}", "first reported day", "white")
       + kpi("End", f"{df.index.max():%Y-%m-%d}", "last reported day", "white") + "</div>")

    roll = df["Total"].rolling(30, min_periods=7).mean()
    ratio = df["Total"] / roll - 1
    show = pd.DataFrame({"Total MU/day": df["Total"]})
    if "CUF_pct" in df:
        show["CUF %"] = df["CUF_pct"].map(lambda v: f"{v:.1f}%")
    if cc:
        show["Capacity MW"] = df[cc].map(lambda v: f"{v:,.0f}")
    show["Reading"] = ratio.map(lambda r: "above trend" if r > .03 else ("below trend" if r < -.03 else "within trend"))
    show.index = show.index.strftime("%Y-%m-%d")
    show.index.name = "Date"
    with st.container(border=True):
        card_head("Preview / chronological edges", "Head and tail rows keep the time axis visible while you inspect the grain.")
        n = st.selectbox("Rows to show", [6, 10, 20, 40], index=1)
    html_table(pd.concat([show.head(n // 2), show.tail(n - n // 2)]), badge_col="Reading")

    md(f'<div class="two"><div class="card orange"><h3>Missing values</h3><div class="big">{int(df.isna().sum().sum()):02d}</div>'
       f'<p>across the dataset</p><div class="mono" style="text-align:right">Duplicate dates / {int(df.index.duplicated().sum()):02d}</div></div>'
       f'<div class="card white"><h3>Target definition</h3><p><b>CUF = Total × 1000 / 24 / Capacity_MW.</b> Total captures the size '
       f'of the installed fleet; CUF removes that growth so seasonal operating quality can be compared on one scale.</p></div></div>')
    st.subheader("Total generation (MU/day) statistics")
    html_table(df["Total"].describe().round(2).to_frame("value"))


def eda():
    df = load_data()
    head("02", "Signal lab", "Exploratory analysis",
         "Trend, calendar effects, and seasonal texture. Change the lens without losing the original time series.")
    tab = st.radio("View", ["Historical", "Monthly", "Yearly", "Seasonal"], horizontal=True, key="eda_tab", label_visibility="collapsed")
    st.markdown("")
    cuf = "CUF_pct" if "CUF_pct" in df else "Total"
    if tab == "Historical":
        with st.container(border=True):
            a, b, c = st.columns([3, 1, 1])
            a.markdown('<p class="ctitle">Historical pulse</p><p class="csub">Total shows strong growth; CUF strips out installed-capacity growth.</p>', unsafe_allow_html=True)
            col = b.selectbox("Series", ["Total", "CUF"])
            w = c.slider("Rolling days", 1, 90, 30)
            s = df["Total"] if col == "Total" else df[cuf]
            st.plotly_chart(signal_fig(s.index, s.values, s.rolling(w).mean().values), use_container_width=True)
    elif tab == "Monthly":
        m = df.groupby("Month")[["Total", cuf]].mean().reset_index()
        for col, t in ((cuf, "Average CUF (%) by calendar month"), ("Total", "Average Total (MU/day) by calendar month")):
            with st.container(border=True):
                card_head(t)
                st.plotly_chart(bar_style(px.bar(m, x="Month", y=col)), use_container_width=True)
    elif tab == "Yearly":
        y = df.groupby("Year").agg(Total=("Total", "mean"), CUF=(cuf, "mean"), Days=("Total", "count")).reset_index()
        with st.container(border=True):
            card_head("Average Total (MU/day) by year", "2017 (from August) and 2022 (to October) are partial years, so compare them with care.")
            st.plotly_chart(bar_style(px.bar(y, x="Year", y="Total")), use_container_width=True)
        html_table(y.set_index("Year").round(3))
    else:
        season = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Summer", 4: "Summer", 5: "Summer", 6: "Monsoon", 7: "Monsoon",
                  8: "Monsoon", 9: "Monsoon", 10: "Post-monsoon", 11: "Post-monsoon"}
        order = ["Winter", "Summer", "Monsoon", "Post-monsoon"]
        d = df.assign(Season=df["Month"].map(season))
        s = d.groupby("Season")[cuf].mean().reindex(order).reset_index()
        with st.container(border=True):
            card_head("Average CUF by season", "Winter Dec-Feb, Summer Mar-May, Monsoon Jun-Sep, Post-monsoon Oct-Nov.")
            st.plotly_chart(bar_style(px.bar(s, x="Season", y=cuf)), use_container_width=True)
        with st.container(border=True):
            card_head("CUF distribution by season")
            fig = px.box(d, x="Season", y=cuf, category_orders={"Season": order})
            fig.update_traces(marker_color=BLUE, line_color=INK, fillcolor=YELLOW)
            st.plotly_chart(style(fig).update_layout(hovermode="closest"), use_container_width=True)


def arima_page():
    head("03", "Statistical bench", "ARIMA forecast",
         f"ARIMA{ARIMA_ORDER} with drift. Differenced once (ADF test), p and q selected by AIC on training data, refit on train + validation before the test.",
         f"order · {ARIMA_ORDER}", dot=True)
    daily = read_csv(MET / "comparison_daily_one_step.csv", index_col=0)
    hz = read_csv(MET / "comparison_horizons.csv")
    if daily is not None and "ARIMA" in daily.index:
        r = daily.loc["ARIMA"]
        result_panel(num(r, "MAE"), num(r, "RMSE"), num(r, "MAPE"), window_of(PRED / "arima_test_predictions.csv"), **NOTE_ARIMA,
                     extra=card_extra("daily", lambda n: n.strip().upper().startswith("ARIMA"),
                                      PRED / "arima_test_predictions.csv", "arima_one_step"))
    else:
        st.warning("Run src/model_comparison.py to produce comparison_daily_one_step.csv.")
    actual_vs_pred(PRED / "arima_test_predictions.csv", ["actual", "arima_one_step"], "Actual vs predicted",
                   "How the model tracks the test signal (one-step-ahead).", "daily")
    if hz is not None:
        card = hz[hz["model"] == "ARIMA"].set_index("horizon").drop(columns="model")
        st.subheader("Multi-day horizons (recursive, rolling origins)")
        html_table(card)
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        img("12_arima_residuals.png", "Residual analysis")
    with c2, st.container(border=True):
        img("13_arima_forecast_30d.png", "30-day forecast")


def sarima_page():
    m = read_json(MET / "sarima_metrics.json")
    head("04", "Seasonal bench", "SARIMA forecast",
         "Monthly mean generation with a 12-month seasonal cycle. Daily data (s = 365) is too heavy for SARIMA and has no useful weekly cycle.",
         "monthly · s = 12", dot=True)
    if m:
        st.markdown(f"**Order:** `{m.get('order')}`  |  **Seasonal order:** `{m.get('seasonal_order')}`")
        r = pick_row(m)
        if r is not None:
            result_panel(num(r, "MAE"), num(r, "RMSE"), num(r, "MAPE"), window_of(PRED / "sarima_test_predictions.csv"), **NOTE_SARIMA,
                         extra=card_extra("monthly", lambda n: "SARIMA" in n.upper(),
                                          PRED / "sarima_test_predictions.csv", "sarima_one_step"))
        t = metric_table(m)
        if t is not None:
            html_table(t)
    else:
        st.warning("sarima_metrics.json not found. Run src/sarima_model.py first.")
    actual_vs_pred(PRED / "sarima_test_predictions.csv", ["actual", "sarima_one_step", "sarima_multi_step"],
                   "Actual vs predicted", "Monthly mean MU/day on the test months.", "monthly")
    with st.container(border=True):
        img("16_sarima_seasonal_forecast.png", "12-month seasonal forecast (indicative only: short history)")
    md('<div class="card yellow"><h3>Method card</h3><p>Monthly aggregation keeps the seasonal period practical at s = 12. '
       'Monthly errors must not be compared directly with the daily ARIMA / LSTM errors.</p></div>')


def lstm_page():
    head("05", "Neural bench", "LSTM forecast",
         "A 30-day input window, regularised recurrent model (LSTM 64 → Dropout 0.2 → Dense 32 → Dense 1), and a capacity-normalised variant for a fairer comparison.",
         "window · 30 days", dot=True)
    which = st.radio("Variant", ["LSTM on raw Total", "LSTM on CUF"], horizontal=True, key="lstm_var", label_visibility="collapsed")
    cuf = which.endswith("CUF")
    m = read_json(MET / ("lstm_cuf_metrics.json" if cuf else "lstm_metrics.json"))
    if m:
        r = pick_row(m)
        if r is not None:
            result_panel(num(r, "MAE"), num(r, "RMSE"), num(r, "MAPE"),
                         window_of(PRED / ("lstm_cuf_test_predictions.csv" if cuf else "lstm_test_predictions.csv")), **lstm_note(cuf),
                         extra=card_extra("daily", lambda n: "LSTM" in n.upper() and (("CUF" in n.upper()) == cuf),
                                          PRED / ("lstm_cuf_test_predictions.csv" if cuf else "lstm_test_predictions.csv")))
        t = metric_table(m)
        if t is not None:
            html_table(t)
        st.caption(f"Epochs run: {m.get('epochs_run')}")
    else:
        st.warning("Metrics file not found. Run the matching LSTM script first.")
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        img("25_lstm_cuf_loss.png" if cuf else "17_lstm_loss.png", "Training and validation loss")
    with c2, st.container(border=True):
        img("26_lstm_cuf_actual_vs_pred.png" if cuf else "18_lstm_actual_vs_pred.png", "Actual vs predicted (test)")
    with st.container(border=True):
        img("27_lstm_cuf_forecast_30d.png" if cuf else "19_lstm_forecast_30d.png", "30-day recursive forecast")
    md('<div class="card yellow"><h3>What the LSTM sees</h3><p>Each prediction looks at the previous 30 days and passes them through '
       'LSTM(64) → Dropout(0.2) → Dense(32) → Dense(1), trained with Adam on MSE loss. The scaler is fitted on training data only and '
       'training stops early when validation loss stops improving, so the test period stays untouched.</p></div>')


def compare_page():
    head("06", "Fair fight", "Model comparison",
         "Every model scored on the same chronological test days. Conclusions rest on one test year and do not prove one method is always better.")
    bn, bmae, daily = best_daily()
    if need(daily, "Run src/model_comparison.py first."):
        naive = [i for i in daily.index if "naive" in str(i).lower()]
        extra = f" Naive 'yesterday' baseline: {daily.loc[naive[0], 'MAE']:.2f}." if naive else ""
        md(f'<div class="card lime"><div class="mono">Best daily one-step model by MAE</div><h3 style="font-size:1.8rem">{escape(str(bn))} · {f2(bmae)} MU/day</h3><p>{extra}</p></div>')
        st.subheader("Daily one-step-ahead")
        html_table(daily.rename_axis("Model"))
        c1, c2 = st.columns(2)
        for col, c in (("MAE", c1), ("RMSE", c2)):
            if col in daily.columns:
                with c, st.container(border=True):
                    card_head(f"{col} (MU/day)")
                    st.plotly_chart(bar_style(px.bar(daily.reset_index(), x=daily.index.name or "index", y=col)), use_container_width=True)
    hz = read_csv(MET / "comparison_horizons.csv")
    if hz is not None:
        st.subheader("Multi-day horizons")
        html_table(hz, index=False)
        with st.container(border=True):
            card_head("MAE by horizon")
            fig = px.bar(hz, x="horizon", y="MAE", color="model", barmode="group", color_discrete_sequence=[BLUE, ORANGE, "#1f9d55", YELLOW])
            fig.update_traces(marker_line_color=INK, marker_line_width=2)
            st.plotly_chart(style(fig).update_layout(hovermode="closest"), use_container_width=True)
    mf = read_csv(MET / "comparison_monthly_fair.csv", index_col=0)
    if mf is not None:
        st.subheader("Monthly, like-for-like")
        html_table(mf.rename_axis("Model"))
        md(f'<div class="card yellow"><div class="mono">Best monthly model by MAE</div><h3>{escape(str(mf["MAE"].idxmin()))} · {mf["MAE"].min():.2f}</h3></div>')
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        img("20_combined_actual_vs_pred.png", "Combined actual vs predicted")
    with c2, st.container(border=True):
        img("23_monthly_fair_comparison.png", "Monthly comparison")


@st.cache_resource
def fit_arima():
    from statsmodels.tsa.arima.model import ARIMA
    y = load_data()["Total"].astype(float).asfreq("D")
    return ARIMA(y, order=ARIMA_ORDER, trend="t").fit()


def forecast_page():
    df = load_data()
    head("07", "Forward look", "Future forecast",
         "Pull a short horizon from the bench. Forecasts use past generation only: no weather data and no magic confidence.", "⚠ uncertainty grows")
    with st.container(border=True):
        card_head("Set the lens", "Choose a model and a horizon.")
        a, b = st.columns(2)
        model = a.selectbox("Model", ["ARIMA", "LSTM (raw Total)", "LSTM (CUF)", "SARIMA (monthly, 12 months)"])
        sarima = model.startswith("SARIMA")
        h = b.selectbox("Horizon (days)", [7, 15, 30], index=1, disabled=sarima)
    out, note = None, ""
    if sarima:
        f = read_csv(PRED / "sarima_future_12m.csv", index_col=0, parse_dates=True)
        if need(f, "sarima_future_12m.csv not found. Run src/sarima_model.py."):
            out = f.iloc[:, :1].copy()
            out.columns = ["forecast_MU_per_day"]
            note = "Monthly mean MU/day. Based on only 63 months of history, so treat it as indicative."
    elif model == "ARIMA":
        with st.spinner("Fitting ARIMA on all data..."):
            fc = fit_arima().get_forecast(h)
        ci = fc.conf_int()
        out = pd.DataFrame({"forecast_MU": fc.predicted_mean.values, "lower_95": ci.iloc[:, 0].values,
                            "upper_95": ci.iloc[:, 1].values}, index=fc.predicted_mean.index)
        note = "ARIMA with drift, refit on all available data. Dotted lines are the 95% interval."
    else:
        name = "lstm_future_30d.csv" if "raw" in model else "lstm_cuf_future_30d.csv"
        f = read_csv(PRED / name, index_col=0, parse_dates=True)
        if need(f, f"{name} not found. Run the matching LSTM script."):
            out = f.iloc[:h, :1].copy()
            out.columns = ["forecast_MU"]
            note = "First days of the 30-day recursive forecast. Recursive forecasts drift towards the average level and have no uncertainty band here."
            if "CUF" in model:
                note += " Installed capacity is held at its last known value."
    if out is None:
        return
    hist = df["Total"].resample("MS").mean() if sarima else df["Total"].iloc[-90:]
    c1, c2 = st.columns([2, 1])
    with c1, st.container(border=True):
        card_head("History meets forecast", f"{model} · {'12 months' if sarima else f'{h}-day horizon'}")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="History", line=dict(color=BLUE, width=2.5)))
        fig.add_trace(go.Scatter(x=out.index, y=out.iloc[:, 0], name="Forecast", mode="lines+markers", line=dict(color=ORANGE, width=2.5)))
        if "lower_95" in out.columns:
            fig.add_trace(go.Scatter(x=out.index, y=out["lower_95"], name="95% lower", line=dict(dash="dot", color="#888")))
            fig.add_trace(go.Scatter(x=out.index, y=out["upper_95"], name="95% upper", line=dict(dash="dot", color="#888")))
        fig.update_layout(yaxis_title="MU/day")
        st.plotly_chart(style(fig, 400), use_container_width=True)
    with c2:
        md(f'<div class="card yellow"><h3>What to carry forward</h3><p>The band is a reminder, not a guarantee. Keep the forecast '
           f'close to its test error and bring weather signals into a future iteration.</p><p style="font-size:.85rem">{escape(note)}</p></div>')
        st.download_button("⬇ Download predictions CSV", out.to_csv().encode(), file_name="solar_forecast.csv", mime="text/csv")
    html_table(out.round(2).rename_axis("Date"))



# ---------------------------------------------------------------- graph gallery (all saved figures)
GALLERY = {
    "EDA": [("01_generation_over_time.png", "Solar generation over time (Total and CUF)"),
            ("02_monthly_average.png", "Average generation by calendar month"),
            ("03_yearly_generation.png", "Mean daily generation by year"),
            ("04_seasonal_generation.png", "CUF by season"),
            ("05_distribution.png", "Distribution of Total and CUF"),
            ("06_rolling_stats.png", "Rolling mean and standard deviation (30 days)"),
            ("07_trend.png", "Trend: 365-day mean and linear fit"),
            ("08_decomposition.png", "Seasonal decomposition (yearly period)"),
            ("09_acf_Total.png", "ACF of Total"),
            ("10_pacf_Total.png", "PACF of Total"),
            ("09_acf_Total_diff1.png", "ACF after first differencing"),
            ("10_pacf_Total_diff1.png", "PACF after first differencing")],
    "ARIMA": [("11_arima_actual_vs_pred.png", "ARIMA actual vs predicted (one-step, test)"),
              ("12_arima_residuals.png", "ARIMA residual analysis"),
              ("13_arima_forecast_30d.png", "ARIMA 30-day forecast")],
    "SARIMA": [("14_sarima_actual_vs_pred.png", "SARIMA actual vs predicted (monthly, test)"),
               ("15_sarima_residuals.png", "SARIMA residual analysis"),
               ("16_sarima_seasonal_forecast.png", "SARIMA 12-month seasonal forecast")],
    "LSTM": [("17_lstm_loss.png", "LSTM training and validation loss"),
             ("18_lstm_actual_vs_pred.png", "LSTM actual vs predicted (test)"),
             ("19_lstm_forecast_30d.png", "LSTM 30-day recursive forecast"),
             ("25_lstm_cuf_loss.png", "LSTM (CUF) training and validation loss"),
             ("26_lstm_cuf_actual_vs_pred.png", "LSTM (CUF) actual vs predicted (test)"),
             ("27_lstm_cuf_forecast_30d.png", "LSTM (CUF) 30-day forecast")],
    "Comparison": [("20_combined_actual_vs_pred.png", "Combined actual vs predicted"),
                   ("21_model_performance_bar.png", "Daily one-step MAE and RMSE"),
                   ("22_horizon_mae.png", "MAE by forecast horizon"),
                   ("23_monthly_fair_comparison.png", "Monthly comparison, like-for-like"),
                   ("24_monthly_fair_mae.png", "Monthly MAE, like-for-like")],
}


def gallery_page():
    total = sum(len(v) for v in GALLERY.values())
    found = sum((GRAPHS / f).exists() for v in GALLERY.values() for f, _ in v)
    head("08", "Every figure", "Graph gallery",
         "All saved figures from the project in one place: exploration, each model, and the comparison.",
         pill=f"{found} of {total} graphs found")
    a, b = st.columns([3, 1])
    group = a.radio("Group", list(GALLERY) + ["All"], horizontal=True, key="gal_group", label_visibility="collapsed")
    per_row = b.radio("Layout", [2, 1], horizontal=True, key="gal_cols", format_func=lambda n: f"{n} per row",
                      label_visibility="collapsed")
    items = [(g, f, c) for g, v in GALLERY.items() if group in (g, "All") for f, c in v]
    for i in range(0, len(items), per_row):
        cols = st.columns(per_row)
        for col, (g, f, c) in zip(cols, items[i:i + per_row]):
            with col, st.container(border=True):
                card_head(c, f"{g} \u00b7 {f}")
                img(f)


# ---------------------------------------------------------------- shell
NAV = ["Overview", "Dataset", "EDA lab", "ARIMA", "SARIMA", "LSTM", "Compare", "Forecast", "Gallery"]
ICON = {"Overview": "▦", "Dataset": "◫", "EDA lab": "⌇", "ARIMA": "∿", "SARIMA": "▥", "LSTM": "✺", "Compare": "⇄", "Forecast": "◷", "Gallery": "▣"}
PAGES = {"Overview": overview, "Dataset": dataset, "EDA lab": eda, "ARIMA": arima_page, "SARIMA": sarima_page,
         "LSTM": lstm_page, "Compare": compare_page, "Forecast": forecast_page, "Gallery": gallery_page}

_SVG = {
    "Overview": "<rect x='3' y='3' width='7' height='7'/><rect x='14' y='3' width='7' height='7'/><rect x='14' y='14' width='7' height='7'/><rect x='3' y='14' width='7' height='7'/>",
    "Dataset": "<ellipse cx='12' cy='5' rx='9' ry='3'/><path d='M3 5v14a9 3 0 0 0 18 0V5'/><path d='M3 12a9 3 0 0 0 18 0'/>",
    "EDA lab": "<path d='M3 3v16a2 2 0 0 0 2 2h16'/><path d='m19 9-5 5-4-4-3 3'/>",
    "ARIMA": "<path d='M22 12h-4l-3 9L9 3l-3 9H2'/>",
    "SARIMA": "<path d='M3 3v16a2 2 0 0 0 2 2h16'/><path d='M18 17V9M13 17V5M8 17v-3'/>",
    "LSTM": "<rect x='4' y='4' width='16' height='16' rx='2'/><rect x='9' y='9' width='6' height='6'/><path d='M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2'/>",
    "Compare": "<path d='M8 3 4 7l4 4'/><path d='M4 7h16'/><path d='m16 21 4-4-4-4'/><path d='M20 17H4'/>",
    "Forecast": "<circle cx='12' cy='12' r='10'/><path d='M12 6v6l4 2'/>",
    "Gallery": "<rect x='3' y='3' width='18' height='18' rx='2'/><circle cx='9' cy='9' r='2'/><path d='m21 15-3.1-3.1a2 2 0 0 0-2.8 0L6 21'/>",
}
_ICON_CSS = ""
for _i, _n in enumerate(NAV, 1):
    _uri = ("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='24' height='24' viewBox='0 0 24 24' fill='none' "
            "stroke='%23111111' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>" + _SVG[_n] + "</svg>")
    _sel = 'section[data-testid="stSidebar"] div[role="radiogroup"]'
    _ICON_CSS += f'{_sel}>label:nth-child({_i})::before,{_sel}>div:nth-child({_i}) label::before{{background-image:url("{_uri}");}}\n'
md(f"<style>{CSS}{_ICON_CSS}</style>")
st.session_state.setdefault("nav", "Overview")

with st.sidebar:
    md('<div class="brand"><div class="logo">☀</div><div><b>SOLAR / BENCH</b><div class="mono">India generation lab</div></div></div>')
    st.radio("Go to", NAV, key="nav", label_visibility="collapsed")
    note = "Capacity keeps the signal honest."
    if DATA.exists():
        _d = load_data()
        _c = cap_col(_d)
        if _c:
            _g = _d[_c].dropna()
            note = f"Capacity grew {_g.iloc[-1] / _g.iloc[0]:.1f}×. CUF keeps the signal honest."
    md(f'<div class="fieldnote"><div class="mono">Field note 07 &nbsp;✳</div><p>{note}</p></div>')

md(f'<div class="topbar"><span class="pill lime">● Live data link</span><span class="mono">{count_files()} result files found</span></div>')

if not DATA.exists():
    st.error("dataset/processed/solar_daily_clean.csv not found. Run src/preprocessing.py first.")
else:
    PAGES[st.session_state.nav]()

md(f'<div class="foot"><span class="mono">POSOCO / Zenodo 7824872 / CC-BY 4.0</span><span class="mono">MCA Project · {escape(TITLE)}</span></div>')
