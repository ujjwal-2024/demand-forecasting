"""Step 9 - Streamlit dashboard.  Run: streamlit run app/dashboard.py"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))  # so `src` imports work on Streamlit Cloud

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import predict

st.set_page_config(page_title="Demand Forecasting", page_icon="📦", layout="wide")


@st.cache_data
def history():
    return predict.load_history()


@st.cache_data
def metrics():
    return pd.read_csv("models/metrics.csv")


@st.cache_data
def importance():
    p = Path("models/feature_importance.csv")
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def forecast(store, item, horizon):
    return predict.forecast(store, item, horizon)


@st.cache_data
def risks(service_level):
    return predict.all_shortage_risks(service_level)


hist = history()
page = st.sidebar.radio("Page", ["Sales trends", "Model comparison", "Forecast", "Shortage alerts"])
st.sidebar.caption(f"Model: {predict.load_meta()['best_model']}")


def pick_series():
    c1, c2 = st.columns(2)
    store = c1.selectbox("Store", sorted(hist["store"].unique()))
    item = c2.selectbox("Item", sorted(hist["item"].unique()))
    return int(store), int(item)


st.title("📦 Smart Demand Forecasting & Inventory")

if page == "Sales trends":
    store, item = pick_series()
    s = hist[(hist["store"] == store) & (hist["item"] == item)].set_index("date")["sales"]
    trend = pd.DataFrame({"daily sales": s, "28-day average": s.rolling(28).mean()})
    st.plotly_chart(px.line(trend, title="Daily sales and trend"), use_container_width=True)
    c1, c2 = st.columns(2)
    dow = s.groupby(s.index.dayofweek).mean().rename(index=dict(enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])))
    c1.plotly_chart(px.bar(dow, title="Average sales by weekday", labels={"value": "units", "index": ""}), use_container_width=True)
    month = s.groupby(s.index.month).mean()
    c2.plotly_chart(px.bar(month, title="Average sales by month (seasonality)", labels={"value": "units", "date": "month"}), use_container_width=True)

elif page == "Model comparison":
    m = metrics()
    st.dataframe(m, use_container_width=True, hide_index=True)
    st.plotly_chart(px.bar(m, x="model", y="MAE", title="Holdout MAE (lower is better)"), use_container_width=True)
    base = m.iloc[0]["MAE"]
    best = m.iloc[1:].sort_values("MAE").iloc[0]
    st.success(f"Best model **{best['model']}** improves MAE by **{(1 - best['MAE'] / base) * 100:.1f}%** over the naive baseline.")
    imp = importance()
    if imp is not None:
        st.plotly_chart(px.bar(imp.head(10).iloc[::-1], x="importance", y="feature", orientation="h", title="Top feature importances"), use_container_width=True)

elif page == "Forecast":
    store, item = pick_series()
    horizon = st.slider("Forecast horizon (days)", 7, 60, 28)
    fc = forecast(store, item, horizon)
    recent = hist[(hist["store"] == store) & (hist["item"] == item)].tail(60)
    fig = go.Figure()
    fig.add_scatter(x=recent["date"], y=recent["sales"], name="History")
    fig.add_scatter(x=fc["date"], y=fc["upper"], line=dict(width=0), showlegend=False)
    fig.add_scatter(x=fc["date"], y=fc["lower"], fill="tonexty", line=dict(width=0), name="95% band")
    fig.add_scatter(x=fc["date"], y=fc["forecast"], name="Forecast")
    fig.update_layout(title="Demand forecast", yaxis_title="units / day")
    st.plotly_chart(fig, use_container_width=True)
    st.metric("Total forecast demand", f"{fc['forecast'].sum():,.0f} units")

else:
    st.subheader("Stock shortage alerts")
    sl = st.select_slider("Service level", [0.90, 0.95, 0.975, 0.99], value=0.95)
    df = risks(sl)
    counts = df["risk"].value_counts()
    c1, c2, c3 = st.columns(3)
    c1.metric("🔴 High risk", int(counts.get("HIGH", 0)))
    c2.metric("🟠 Medium risk", int(counts.get("MEDIUM", 0)))
    c3.metric("🟢 Low risk", int(counts.get("LOW", 0)))
    show = st.multiselect("Show", ["HIGH", "MEDIUM", "LOW"], default=["HIGH", "MEDIUM"])
    cols = ["store", "item", "risk", "current_stock", "reorder_point", "demand_during_lead_time",
            "safety_stock", "lead_time_days", "days_of_cover", "expected_stockout_date", "reorder_qty_suggestion"]
    st.dataframe(df[df["risk"].isin(show)][cols], use_container_width=True, hide_index=True)
    st.caption("HIGH = stock won't last the supplier lead time. MEDIUM = below reorder point (demand during lead time + safety stock).")
