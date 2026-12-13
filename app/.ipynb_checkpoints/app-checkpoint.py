"""Superstore Sales Dashboard: Streamlit app for Synent Internship Task 5 (Sales Data Analysis)."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Superstore Sales Dashboard", page_icon="🛒", layout="wide")

DEFAULT_FILE = Path(__file__).parent / "data" / "Sample-Superstore.csv"
REQUIRED = ["Order ID", "Order Date", "Segment", "Region", "State", "Category", "Sub-Category",
            "Product Name", "Sales", "Quantity", "Discount", "Profit"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def read_csv(source) -> pd.DataFrame:
    try:
        return pd.read_csv(source)
    except UnicodeDecodeError:                       # the Kaggle copy is often latin-1
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_csv(source, encoding="latin-1")


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    df = raw.dropna(subset=["Order Date", "Sales"]).copy()     # drops stray non-order rows
    df = df.drop_duplicates()
    df["Order Date"] = pd.to_datetime(df["Order Date"])
    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    df["YearMonth"] = df["Order Date"].dt.to_period("M").dt.to_timestamp()
    return df


@st.cache_data
def load_default() -> pd.DataFrame:
    return clean(read_csv(DEFAULT_FILE))


def margin(g: pd.DataFrame) -> float:
    return g["Profit"].sum() / g["Sales"].sum() * 100


# ---------------------------------------------------------------- data source
st.sidebar.title("🛒 Superstore")
upload = st.sidebar.file_uploader("Upload your own Superstore CSV (optional)", type="csv")
try:
    df = clean(read_csv(upload)) if upload is not None else load_default()
except Exception as e:                                         # noqa: BLE001
    st.sidebar.error(f"Could not use that file: {e}")
    df = load_default()

# ---------------------------------------------------------------- filters
st.sidebar.header("Filters")


def multi(label, col):
    opts = sorted(df[col].dropna().unique())
    return st.sidebar.multiselect(label, opts, default=opts)


years = multi("Year", "Year")
regions = multi("Region", "Region")
segments = multi("Segment", "Segment")
cats = multi("Category", "Category")
f = df[df["Year"].isin(years) & df["Region"].isin(regions) & df["Segment"].isin(segments) & df["Category"].isin(cats)]

st.title("🛒 Superstore Sales Dashboard")
st.caption("Synent Internship Task 5 · Monthly revenue trends, top products and profit analysis · by Chandika Ganewatte")

if f.empty:
    st.warning("No data for these filters. Try selecting more options.")
    st.stop()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Sales", f"${f['Sales'].sum():,.0f}")
k2.metric("Profit", f"${f['Profit'].sum():,.0f}")
k3.metric("Profit margin", f"{margin(f):.1f}%")
k4.metric("Orders", f"{f['Order ID'].nunique():,}")
k5.metric("Avg order value", f"${f['Sales'].sum() / f['Order ID'].nunique():,.0f}")

t_rev, t_prod, t_profit, t_data = st.tabs(["📈 Revenue trends", "🏆 Top products", "💰 Profit analysis", "🗂 Data"])

# ---------------------------------------------------------------- revenue
with t_rev:
    monthly = f.groupby("YearMonth", as_index=False)["Sales"].sum().sort_values("YearMonth")
    monthly["3-month average"] = monthly["Sales"].rolling(3).mean()
    fig = px.line(monthly, x="YearMonth", y=["Sales", "3-month average"], markers=True, title="Monthly revenue")
    fig.update_layout(yaxis_title="Sales ($)", xaxis_title="", legend_title="")
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    yearly = f.groupby("Year", as_index=False)[["Sales", "Profit"]].sum()
    yearly["Sales growth %"] = yearly["Sales"].pct_change().mul(100).round(1)
    c1.plotly_chart(px.bar(yearly, x="Year", y=["Sales", "Profit"], barmode="group", title="Yearly sales and profit"),
                    width="stretch")
    c1.dataframe(yearly.round(1), hide_index=True, width="stretch")

    heat = f.pivot_table(index="Month", columns="Year", values="Sales", aggfunc="sum")
    heat.index = [MONTHS[m - 1] for m in heat.index]
    c2.plotly_chart(px.imshow(heat, text_auto=",.0f", aspect="auto", color_continuous_scale="YlGnBu",
                              title="Sales by month and year"), width="stretch")

# ---------------------------------------------------------------- products
with t_prod:
    c1, c2 = st.columns([1, 3])
    metric = c1.selectbox("Rank products by", ["Sales", "Profit", "Quantity"])
    n = c1.slider("How many", 5, 25, 10)
    prod = f.groupby("Product Name", as_index=False).agg(Sales=("Sales", "sum"), Profit=("Profit", "sum"),
                                                          Quantity=("Quantity", "sum"))
    top = prod.sort_values(metric, ascending=False).head(n).sort_values(metric)
    top["Result"] = top["Profit"].apply(lambda p: "Profitable" if p >= 0 else "Loss-making")
    top["Label"] = top["Product Name"].str.slice(0, 45)
    fig = px.bar(top, x=metric, y="Label", orientation="h", color="Result",
                 color_discrete_map={"Profitable": "#2e8b57", "Loss-making": "#dc143c"},
                 title=f"Top {n} products by {metric.lower()}", hover_data=["Sales", "Profit", "Quantity"])
    fig.update_layout(yaxis_title="")
    c2.plotly_chart(fig, width="stretch")

    sub = f.groupby("Sub-Category", as_index=False)[["Sales", "Profit"]].sum().sort_values("Sales")
    st.plotly_chart(px.bar(sub, x=["Sales", "Profit"], y="Sub-Category", orientation="h", barmode="group",
                           title="Sales vs profit by sub-category"), width="stretch")

    st.subheader("Biggest loss-making products")
    st.dataframe(prod.sort_values("Profit").head(10).round(0), hide_index=True, width="stretch")

# ---------------------------------------------------------------- profit
with t_profit:
    c1, c2 = st.columns(2)
    sc = f.groupby("Sub-Category").agg(Sales=("Sales", "sum"), Profit=("Profit", "sum")).reset_index()
    sc["Margin %"] = sc["Profit"] / sc["Sales"] * 100
    sc = sc.sort_values("Profit")
    sc["Result"] = sc["Profit"].apply(lambda p: "Profit" if p >= 0 else "Loss")
    c1.plotly_chart(px.bar(sc, x="Profit", y="Sub-Category", orientation="h", color="Result",
                           color_discrete_map={"Profit": "#2e8b57", "Loss": "#dc143c"},
                           title="Profit by sub-category"), width="stretch")

    dim = c2.radio("Margin by", ["Region", "Segment", "Category", "Ship Mode"], horizontal=True) \
        if "Ship Mode" in f.columns else c2.radio("Margin by", ["Region", "Segment", "Category"], horizontal=True)
    m = f.groupby(dim).apply(margin, include_groups=False).reset_index(name="Margin %")
    c2.plotly_chart(px.bar(m, x=dim, y="Margin %", text_auto=".1f", title=f"Profit margin % by {dim.lower()}"),
                    width="stretch")

    c3, c4 = st.columns(2)
    state = f.groupby("State")["Profit"].sum().sort_values()
    ext = pd.concat([state.head(8), state.tail(8)]).reset_index()
    ext["Result"] = ext["Profit"].apply(lambda p: "Profit" if p >= 0 else "Loss")
    c3.plotly_chart(px.bar(ext, x="Profit", y="State", orientation="h", color="Result",
                           color_discrete_map={"Profit": "#2e8b57", "Loss": "#dc143c"},
                           title="Most and least profitable states"), width="stretch")

    bands = pd.cut(f["Discount"], [-0.001, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 1],
                   labels=["0%", "0-10%", "10-20%", "20-30%", "30-40%", "40-50%", ">50%"])
    d = f.groupby(bands, observed=True).apply(margin, include_groups=False).reset_index(name="Margin %")
    d.columns = ["Discount band", "Margin %"]
    c4.plotly_chart(px.bar(d, x="Discount band", y="Margin %", text_auto=".1f",
                           title="Profit margin % by discount band"), width="stretch")

    loss = f[f["Profit"] < 0]
    st.info(f"**{len(loss):,} order lines ({len(loss) / len(f) * 100:.1f}%) lose money**, "
            f"costing ${abs(loss['Profit'].sum()):,.0f}. Deep discounts are the main driver.")

# ---------------------------------------------------------------- data
with t_data:
    st.write(f"{len(f):,} order lines")
    st.dataframe(f.drop(columns=["YearMonth"]), width="stretch", hide_index=True)
    st.download_button("⬇️ Download filtered data (CSV)", f.drop(columns=["YearMonth"]).to_csv(index=False).encode(),
                       "superstore_filtered.csv", "text/csv")
