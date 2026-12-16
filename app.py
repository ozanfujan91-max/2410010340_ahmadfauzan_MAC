from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Segmentasi Pelanggan Mall", layout="wide")

DIR = Path(__file__).parent
STRATEGI = {
    "Pendapatan tinggi, belanja tinggi": "Program loyalitas dan penawaran premium.",
    "Pendapatan tinggi, belanja rendah": "Promosi personal untuk mendorong transaksi.",
    "Pendapatan rendah, belanja tinggi": "Diskon paket dan program poin.",
    "Pendapatan rendah, belanja rendah": "Promo hemat.",
    "Pendapatan menengah, belanja menengah": "Penawaran musiman untuk menaikkan frekuensi belanja.",
}


@st.cache_resource
def load_model():
    return joblib.load(DIR / "model_segmentasi.joblib")


@st.cache_data
def load_data():
    return pd.read_csv(DIR / "hasil_klaster.csv")


bundle, df = load_model(), load_data()
names, features = bundle["names"], bundle["features"]


def predict(data):
    X = bundle["scaler"].transform(data[features])
    return [int(c) for c in bundle["model"].predict(X)]


def plot(point=None):
    fig, ax = plt.subplots(figsize=(8, 5))
    for c, g in df.groupby("Cluster"):
        ax.scatter(g["Income"], g["SpendingScore"], label=names.get(c, "Noise"), alpha=0.7)
    if point:
        ax.scatter(*point, marker="*", s=300, c="black", label="Pelanggan baru")
    ax.set_xlabel("Pendapatan tahunan (ribu $)")
    ax.set_ylabel("Spending score")
    ax.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    st.pyplot(fig)
    plt.close(fig)


st.title("Segmentasi Pelanggan Mall")
st.caption("Data mining metode KDD (clustering)")
a, b, c = st.columns(3)
a.metric("Model", f'{bundle["method"]} ({bundle["params"]})')
b.metric("Silhouette score", f'{bundle["silhouette"]:.3f}')
c.metric("Jumlah data", len(df))

tab1, tab2, tab3 = st.tabs(["Prediksi 1 pelanggan", "Prediksi file CSV", "Ringkasan klaster"])

with tab1:
    left, right = st.columns([1, 2])
    with left:
        income = st.number_input("Pendapatan tahunan (ribu $)", 0, 300, 60)
        score = st.slider("Spending score", 1, 100, 50)
        cluster = predict(pd.DataFrame({"Income": [income], "SpendingScore": [score]}))[0]
        st.success(f"Cluster {cluster}: {names[cluster]}")
        st.info(f"Strategi: {STRATEGI.get(names[cluster], '-')}")
        if not (df["Income"].min() <= income <= df["Income"].max()):
            st.warning("Pendapatan di luar rentang data latih, hasil kurang dapat diandalkan.")
    with right:
        plot((income, score))

with tab2:
    file = st.file_uploader("CSV dengan kolom seperti Mall_Customers.csv", type="csv")
    if file:
        data = pd.read_csv(file).rename(columns={
            "Annual Income (k$)": "Income", "Spending Score (1-100)": "SpendingScore"})
        if not set(features) <= set(data.columns):
            st.error("Kolom pendapatan dan spending score tidak ditemukan.")
        else:
            data[features] = data[features].apply(pd.to_numeric, errors="coerce")
            valid = data.dropna(subset=features).copy()
            if len(valid) < len(data):
                st.warning(f"{len(data) - len(valid)} baris kosong atau bukan angka dilewati.")
            if valid.empty:
                st.error("Tidak ada baris yang bisa diproses.")
            else:
                valid["Cluster"] = predict(valid)
                valid["Segmen"] = valid["Cluster"].map(names)
                st.dataframe(valid, hide_index=True)
                st.download_button("Unduh hasil", valid.to_csv(index=False),
                                   "hasil_segmentasi.csv", "text/csv")

with tab3:
    summary = df.groupby("Cluster").agg(
        Jumlah=("Cluster", "size"), Usia=("Age", "mean"),
        Pendapatan=("Income", "mean"), SpendingScore=("SpendingScore", "mean")).round(1)
    summary.insert(0, "Segmen", summary.index.map(names))
    summary["Strategi"] = summary["Segmen"].map(STRATEGI)
    st.dataframe(summary.reset_index(), hide_index=True)
    st.bar_chart(summary.set_index("Segmen")["Jumlah"])
    plot()
