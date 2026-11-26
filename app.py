# ============================================================
# app.py - Aplikasi Web Streamlit Kelompok 2 (05TPLP013)
# Dataset  : Breast Cancer Wisconsin Diagnostic (WDBC)
# Isi      : Rangkuman tugas Pekan 1, 2, 4 (EDA & PCA), dan 5 + form prediksi
# Jalankan : streamlit run app.py
# File yang dibutuhkan di folder yang sama: wdbc.data
# ============================================================

# ---------- 1. MEMANGGIL ALAT (library) ----------
import io
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    log_loss, confusion_matrix, classification_report,
)

# ---------- 2. PENGATURAN HALAMAN DAN WARNA PASTEL ----------
st.set_page_config(
    page_title="Klasifikasi Tumor Payudara (WDBC) - Kelompok 2",
    page_icon="🌸",
    layout="wide",
)

SEED = 42
PINK, BLUE, LAV, INK = "#F4A6C3", "#9CC5F0", "#CDB8F0", "#3D4A66"
DEEP_PINK = "#E06D9B"
WARNA = {"B": BLUE, "M": PINK, 0: BLUE, 1: PINK}  # B/0 = jinak (biru), M/1 = ganas (pink)

# Tampilan (CSS): latar putih bersih, sidebar pastel, kartu beraksen kiri, kotak callout
st.markdown(f"""
<style>
.stApp {{ background: linear-gradient(180deg, #FFFFFF 0%, #FFF8FB 100%); }}
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, #F3F8FF 0%, #FFF3F8 100%); border-right: 1px solid #ECEFF7; }}
h1, h2, h3, h4 {{ color: {INK}; }}

/* Hero Banner */
.hero {{
    background: linear-gradient(120deg, #F49AC1 0%, #98C1EE 100%);
    border-radius: 18px;
    padding: 30px 36px;
    margin-bottom: 10px;
    box-shadow: 0 6px 20px rgba(160, 185, 230, 0.25);
}}
.hero h1 {{ margin: 0 0 8px 0; font-size: 2.05rem; color: #FFFFFF !important; text-shadow: 0 1px 4px rgba(61,74,102,0.18); }}
.hero p {{ margin: 0; color: #FFFFFF; font-size: 1.02rem; opacity: 0.96; }}

.kredit-baris {{
    font-size: 0.85rem;
    color: #7A86A1;
    margin-bottom: 18px;
    padding-left: 4px;
}}

/* Kartu Angka Beraksen Kiri (Modern Dashboard Style) */
.kartu {{
    background: #FFFFFF;
    border-radius: 14px;
    padding: 16px 20px;
    border: 1px solid #EEF1F8;
    box-shadow: 0 3px 12px rgba(150, 175, 220, 0.16);
    height: 100%;
}}
.kartu .judul {{ font-size: 0.82rem; color: #7C89A6; margin-bottom: 4px; }}
.kartu .nilai {{ font-size: 1.85rem; font-weight: 700; color: {INK}; line-height: 1.2; }}
.kartu .ket {{ font-size: 0.78rem; color: #8A96B0; margin-top: 4px; }}
.kartu.pink {{ border-left: 5px solid {PINK}; }}
.kartu.biru {{ border-left: 5px solid {BLUE}; }}
.kartu.ungu {{ border-left: 5px solid {LAV}; }}

/* Kotak Callout Masalah Utama */
.callout {{
    background: #FFF5F9;
    border-left: 5px solid {DEEP_PINK};
    border-radius: 10px;
    padding: 16px 20px;
    margin: 14px 0 18px 0;
    border-top: 1px solid #FADCE8;
    border-right: 1px solid #FADCE8;
    border-bottom: 1px solid #FADCE8;
}}
.callout .label {{
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: {DEEP_PINK};
    text-transform: uppercase;
    margin-bottom: 6px;
}}
.callout .isi {{
    font-size: 0.96rem;
    color: {INK};
    line-height: 1.55;
}}

/* Kartu Langkah / Alur */
.langkah {{
    background: #F6FAFF;
    border-radius: 14px;
    padding: 16px 18px;
    border: 1px solid #DCE8F8;
    height: 100%;
}}

/* Kotak Hasil Prediksi */
.hasil {{ border-radius: 18px; padding: 22px 26px; margin: 8px 0 14px 0; }}
.hasil.jinak {{ background: #E7F2FE; border: 2px solid {BLUE}; }}
.hasil.ganas {{ background: #FFE6F0; border: 2px solid {PINK}; }}
.hasil h2 {{ margin: 0 0 4px 0; }}
.bar {{ background: #EEF1F7; border-radius: 12px; height: 18px; overflow: hidden; margin: 4px 0 12px 0; }}
.bar > div {{ height: 100%; border-radius: 12px; }}

/* Tombol & Tab */
.stButton > button[kind="primary"], .stDownloadButton > button {{
    background: {PINK};
    color: #4A2540;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    padding: 0.5rem 1.4rem;
}}
.stButton > button[kind="primary"]:hover, .stDownloadButton > button:hover {{
    background: #EE8AB2;
    color: #3A1B30;
}}
button[data-baseweb="tab"] {{ font-weight: 600; }}
div[data-testid="stExpander"] {{ border-radius: 12px; border: 1px solid #DCE8F7; background: #FFFFFF; }}
</style>
""", unsafe_allow_html=True)

# Gaya grafik Matplotlib / Seaborn agar serasi dengan tema pastel
sns.set_theme(style="whitegrid", rc={
    "axes.edgecolor": "#D7DFEE", "grid.color": "#E9EEF7", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.titlecolor": INK, "figure.facecolor": "white",
    "axes.titleweight": "bold", "axes.titlesize": 12,
})


def tampil(fig):
    """Menampilkan grafik di web lalu menutupnya agar memori tidak penuh."""
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def kartu(judul, nilai, ket="", warna="biru"):
    """Kartu angka ringkasan berwarna pastel dengan aksen kiri."""
    return (
        f'<div class="kartu {warna}">'
        f'<div class="judul">{judul}</div>'
        f'<div class="nilai">{nilai}</div>'
        f'<div class="ket">{ket}</div>'
        f'</div>'
    )


def baris_kartu(daftar):
    """Menampilkan beberapa kartu sejajar. daftar = [(judul, nilai, ket, warna), ...]"""
    for kolom, isi in zip(st.columns(len(daftar)), daftar):
        kolom.markdown(kartu(*isi), unsafe_allow_html=True)


# ---------- 3. DATA & MODEL ----------
BASE = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension",
]
KOLOM = ["id", "diagnosis"] + [f"{f}_{s}" for s in ["mean", "se", "worst"] for f in BASE]
FITUR = KOLOM[2:]

ARTI = {
    "radius": ("Radius", "Rata-rata jarak dari pusat ke tepi inti sel"),
    "texture": ("Texture", "Variasi tingkat keabuan pada citra inti sel"),
    "perimeter": ("Perimeter", "Keliling inti sel"),
    "area": ("Area", "Luas inti sel"),
    "smoothness": ("Smoothness", "Kehalusan tepi (variasi panjang radius)"),
    "compactness": ("Compactness", "Kepadatan bentuk (perimeter² / area − 1)"),
    "concavity": ("Concavity", "Tingkat cekungan pada tepi inti sel"),
    "concave_points": ("Concave points", "Jumlah titik cekung pada tepi inti sel"),
    "symmetry": ("Symmetry", "Kesimetrisan bentuk inti sel"),
    "fractal_dimension": ("Fractal dimension", "Kerumitan garis tepi ('coastline' − 1)"),
}
BENTUK = {"mean": "Rata-rata (mean)", "se": "Galat baku (SE)", "worst": "Nilai terburuk (worst)"}
NAMA_KELAS = {0: "Benign (Jinak)", 1: "Malignant (Ganas)"}

DATA_PATH = Path(__file__).parent / "wdbc.data"


@st.cache_data
def baca_data(isi: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(isi), header=None, names=KOLOM)
    df["target"] = (df["diagnosis"] == "M").astype(int)  # Benign = 0, Malignant = 1
    return df


def muat_data() -> pd.DataFrame:
    if DATA_PATH.exists():
        return baca_data(DATA_PATH.read_bytes())
    st.warning("File **wdbc.data** tidak ditemukan di folder aplikasi. Silakan unggah filenya di bawah ini.")
    up = st.file_uploader("Unggah wdbc.data", type=["data", "csv", "txt"])
    if up is None:
        st.stop()
    return baca_data(up.getvalue())


@st.cache_data
def pisah_data(df: pd.DataFrame):
    return train_test_split(df[FITUR], df["target"], test_size=0.2, random_state=SEED, stratify=df["target"])


@st.cache_resource
def latih_model(X_tr, y_tr):
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("logistic_regression", LogisticRegression(solver="lbfgs", max_iter=1000, random_state=SEED)),
    ])
    return model.fit(X_tr, y_tr)


def metrik(y_true, pred, prob=None):
    hasil = {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1-score": f1_score(y_true, pred, zero_division=0),
    }
    if prob is not None:
        hasil["Log Loss"] = log_loss(y_true, prob)
    return hasil


def gambar_confusion(cm, judul):
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap=sns.light_palette(BLUE, as_cmap=True), cbar=False,
        xticklabels=["Jinak", "Ganas"], yticklabels=["Jinak", "Ganas"], ax=ax,
        annot_kws={"size": 16, "weight": "bold"}, linewidths=2, linecolor="white",
    )
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(judul)
    return fig


df = muat_data()
X_tr, X_te, y_tr, y_te = pisah_data(df)
model = latih_model(X_tr, y_tr)
pred_te = model.predict(X_te)
prob_te = model.predict_proba(X_te)
M_UTAMA = metrik(y_te, pred_te, prob_te)


# ============================================================
# HALAMAN 1: BERANDA
# ============================================================
def halaman_beranda():
    st.markdown("""
    <div class="hero">
        <h1>🌸 Klasifikasi Tumor Payudara (WDBC)</h1>
        <p>Optimasi L-BFGS, EDA, PCA, dan Prediksi Logistic Regression pada dataset Breast Cancer Wisconsin (Diagnostic): jinak (B) vs ganas (M)</p>
    </div>
    <div class="kredit-baris">
        Disusun oleh: <b>Adelya Revalina</b> (241011403324), <b>Risma Yanti</b> (241011401593), dan <b>Salma Maulida Al Khansa</b> (241011402287)
    </div>
    """, unsafe_allow_html=True)

    n_b, n_m = int((df.target == 0).sum()), int((df.target == 1).sum())
    kosong = int(df[KOLOM].isna().sum().sum())
    rasio = n_b / n_m

    baris_kartu([
        ("Sampel pasien", f"{len(df)}", "baris data WDBC", "pink"),
        ("Fitur numerik", f"{len(FITUR)}", "10 karakteristik × 3 bentuk", "biru"),
        ("Missing value", f"{kosong}", "data bersih siap pakai", "ungu"),
        ("Rasio jinak : ganas", f"{rasio:.2f} : 1".replace(".", ","), f"{n_b} jinak / {n_m} ganas", "pink"),
    ])

    st.markdown("### Tentang proyek")
    st.write(
        "Website ini merangkum seluruh pengerjaan tugas mata kuliah **Machine Learning** (Kelas 05TPLP013, Universitas Pamulang) "
        "pada dataset **Breast Cancer Wisconsin Diagnostic (WDBC)**: mulai dari pengenalan karakteristik dan kualitas data (Pekan 1), "
        "optimasi **Logistic Regression dengan solver L-BFGS** (Pekan 2), analisis **10 masalah kritis EDA** dan **reduksi dimensi PCA** (Pekan 4), "
        "hingga **evaluasi model dan simulasi prediksi interaktif** (Pekan 5). Semua angka dan grafik dihitung langsung dari file `wdbc.data`."
    )

    st.markdown("""
    <div class="callout">
        <div class="label">Masalah Utama & Fokus Evaluasi</div>
        <div class="isi">
            Dalam kasus deteksi kanker, <b>kasus ganas yang terlewat (<i>false negative</i>)</b> jauh lebih berbahaya daripada kasus jinak yang terprediksi ganas.
            Oleh karena itu, <b>Recall kelas ganas (Malignant)</b> menjadi metrik prioritas pendamping Accuracy pada pemodelan ini.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Alur website")
    c1, c2, c3 = st.columns(3)
    c1.markdown(
        '<div class="langkah"><b>1 · Pengantar & Eksplorasi</b><br><br>'
        'Pelajari struktur, kualitas data, statistik deskriptif, serta pengujian 10 risiko kritis pada Exploratory Data Analysis (EDA).</div>',
        unsafe_allow_html=True,
    )
    c2.markdown(
        '<div class="langkah"><b>2 · Pengolahan & Model</b><br><br>'
        'Lihat bagaimana 30 fitur diringkas dengan PCA dan dilatih menggunakan Pipeline <i>StandardScaler + Logistic Regression (L-BFGS)</i>.</div>',
        unsafe_allow_html=True,
    )
    c3.markdown(
        '<div class="langkah"><b>3 · Penerapan Prediksi</b><br><br>'
        'Uji model secara langsung lewat simulasi input satu pasien maupun unggah file CSV untuk prediksi banyak pasien sekaligus.</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# HALAMAN 2: TENTANG DATASET (PEKAN 1)
# ============================================================
def halaman_dataset():
    st.title("📄 Tentang Dataset (WDBC)")
    st.caption("Pekan 1 · Mengenali struktur, kualitas data, statistik deskriptif, dan visualisasi awal sebelum pemodelan.")
    t1, t2, t3, t4 = st.tabs(["📋 Ringkasan", "✅ Kualitas Data", "🧮 Statistik", "📈 Grafik"])

    with t1:
        baris_kartu([
            ("Jumlah baris", f"{df.shape[0]}", "sampel pasien", "biru"),
            ("Jumlah kolom", f"{df.shape[1] - 1}", "ID + diagnosis + 30 fitur", "pink"),
            ("Fitur numerik", f"{len(FITUR)}", "10 karakteristik × 3 bentuk", "ungu"),
        ])
        st.markdown("#### Lima baris pertama")
        st.dataframe(df.drop(columns="target").head(), use_container_width=True)
        st.markdown("#### Arti kolom-kolom dataset")
        st.markdown(
            "Kolom **ID** hanya identitas sampel (tidak dipakai sebagai fitur), kolom **Diagnosis** adalah label (**B** = jinak, **M** = ganas), "
            "dan **30 kolom lain** adalah fitur numerik. Tiap karakteristik inti sel dihitung dalam 3 bentuk: "
            "**mean** (rata-rata), **se** (galat baku), dan **worst** (rata-rata 3 nilai terbesar)."
        )
        st.table(pd.DataFrame([(v[0], v[1]) for v in ARTI.values()], columns=["Karakteristik", "Artinya"]))
        with st.expander("Lihat tipe data tiap kolom"):
            st.dataframe(df.drop(columns="target").dtypes.astype(str).rename("Tipe Data").to_frame(), use_container_width=True)

    with t2:
        kosong, dup, id_dup = int(df[KOLOM].isna().sum().sum()), int(df[KOLOM].duplicated().sum()), int(df["id"].duplicated().sum())
        baris_kartu([
            ("Nilai kosong", kosong, "tidak ada" if kosong == 0 else "perlu ditangani", "biru"),
            ("Baris duplikat", dup, "tidak ada" if dup == 0 else "perlu dicek", "pink"),
            ("ID duplikat", id_dup, "tidak ada" if id_dup == 0 else "perlu dicek", "ungu"),
        ])
        if kosong + dup + id_dup == 0:
            st.success("Data bersih: tidak ditemukan nilai kosong, baris duplikat, maupun ID duplikat.")
        else:
            st.warning("Ada masalah kualitas data, silakan periksa.")

        st.markdown("#### Distribusi diagnosis")
        hitung = df["diagnosis"].value_counts().reindex(["B", "M"])
        c1, c2 = st.columns([3, 2])
        with c1:
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            sns.barplot(x=hitung.index, y=hitung.values, palette=[BLUE, PINK], hue=hitung.index, legend=False, ax=ax)
            ax.set_xlabel("Diagnosis (B = Benign, M = Malignant)")
            ax.set_ylabel("Jumlah sampel")
            ax.set_title("Distribusi Diagnosis")
            for wadah in ax.containers:
                ax.bar_label(wadah)
            tampil(fig)
        with c2:
            st.dataframe(pd.DataFrame({"Jumlah": hitung, "Persentase (%)": (hitung / hitung.sum() * 100).round(2)}), use_container_width=True)
            st.caption("Kelas jinak (62,74%) lebih banyak daripada ganas (37,26%), dengan rasio ketidakseimbangan ringan.")

    with t3:
        grup = st.radio("Tampilkan fitur", ["Semua", "mean", "se", "worst"], horizontal=True)
        kolom = FITUR if grup == "Semua" else [f for f in FITUR if f.endswith(f"_{grup}")]
        stat = df[kolom].describe().T
        stat["median"], stat["variance"] = df[kolom].median(), df[kolom].var()
        stat = stat[["count", "mean", "median", "std", "variance", "min", "25%", "50%", "75%", "max"]]
        st.dataframe(stat.round(4), use_container_width=True, height=420)
        st.caption("Statistik meliputi rata-rata, median, standar deviasi, varians, minimum, kuartil, dan maksimum.")

    with t4:
        jenis = st.radio("Pilih grafik", ["Histogram", "Scatter plot", "Boxplot per diagnosis", "Korelasi"], horizontal=True)
        if jenis == "Histogram":
            pilih = st.multiselect("Pilih fitur (maks. 4)", FITUR, default=["radius_mean", "texture_mean", "area_mean"], max_selections=4)
            if pilih:
                fig, axes = plt.subplots(1, len(pilih), figsize=(4.6 * len(pilih), 3.8), squeeze=False)
                for ax, f in zip(axes[0], pilih):
                    sns.histplot(data=df, x=f, kde=True, color=BLUE, ax=ax)
                    ax.set_title(f"Distribusi {f}")
                    ax.set_ylabel("Frekuensi")
                tampil(fig)
        elif jenis == "Scatter plot":
            c1, c2 = st.columns(2)
            sx = c1.selectbox("Sumbu X", FITUR, index=FITUR.index("radius_mean"))
            sy = c2.selectbox("Sumbu Y", FITUR, index=FITUR.index("area_mean"))
            fig, ax = plt.subplots(figsize=(7.5, 5))
            sns.scatterplot(data=df, x=sx, y=sy, hue="diagnosis", palette=WARNA, alpha=0.8, ax=ax)
            ax.set_title(f"Hubungan {sx} dan {sy}")
            tampil(fig)
        elif jenis == "Boxplot per diagnosis":
            f = st.selectbox("Pilih fitur", FITUR, index=FITUR.index("area_mean"))
            fig, ax = plt.subplots(figsize=(6, 4.2))
            sns.boxplot(data=df, x="diagnosis", y=f, hue="diagnosis", palette=WARNA, legend=False, order=["B", "M"], ax=ax)
            ax.set_title(f"{f} berdasarkan diagnosis")
            tampil(fig)
        else:
            g = st.radio("Kelompok fitur", ["mean", "se", "worst"], horizontal=True)
            kol = [f for f in FITUR if f.endswith(f"_{g}")]
            fig, ax = plt.subplots(figsize=(9, 6.5))
            sns.heatmap(
                df[kol].corr(), annot=True, fmt=".2f", cmap=sns.diverging_palette(220, 350, as_cmap=True),
                center=0, linewidths=1, linecolor="white", ax=ax, annot_kws={"size": 8},
            )
            ax.set_title(f"Korelasi fitur kelompok {g}")
            tampil(fig)
            st.caption("Radius, perimeter, dan area berkorelasi sangat kuat karena sama-sama mengukur ukuran inti sel.")


# ============================================================
# HALAMAN 3: EKSPLORASI DATA / EDA 10 MASALAH (PEKAN 4 bagian 1)
# ============================================================
def hitung_vif(data):
    R = np.corrcoef(data.values.astype(float).T)
    return pd.DataFrame({"Fitur": data.columns, "VIF": np.diag(np.linalg.pinv(R))})


def skor_mod_z(s):
    med = s.median()
    mad = (s - med).abs().median()
    return np.zeros(len(s)) if mad == 0 else 0.6745 * (s - med) / mad


@st.cache_data
def eda_hitung(_df, _Xtr, _Xte, _ytr, _yte):
    X = _df[FITUR]
    y = _df["target"]
    hasil = {}

    # 1. Data leakage
    Xs = StandardScaler().fit_transform(X)
    a, b, c, d = train_test_split(Xs, y, test_size=0.2, random_state=SEED, stratify=y)
    acc_bocor = LogisticRegression(max_iter=1000).fit(a, c).score(b, d)
    pipa = Pipeline([("s", StandardScaler()), ("m", LogisticRegression(max_iter=1000))]).fit(_Xtr, _ytr)
    hasil[1] = (acc_bocor, pipa.score(_Xte, _yte))

    # 2. Skewness
    skew0 = _Xtr["area_se"].skew()
    std = pd.Series(StandardScaler().fit_transform(_Xtr[["area_se"]]).ravel())
    pt = pd.Series(PowerTransformer(method="yeo-johnson").fit_transform(_Xtr[["area_se"]]).ravel())
    hasil[2] = (skew0, std.skew(), pt.skew(), std, pt)

    # 3. Listwise deletion
    sim = _df.copy()
    np.random.seed(SEED)
    mask = (sim["area_worst"] > 1000) & (np.random.rand(len(sim)) < 0.3)
    sim.loc[mask, "area_se"] = np.nan
    dropped = sim.dropna()
    imp = sim.copy()
    kolom_num = imp.select_dtypes(include=[np.number]).columns.drop("target")
    imp[kolom_num] = KNNImputer(n_neighbors=5).fit_transform(imp[kolom_num])
    hasil[3] = (len(sim), len(dropped), dropped["target"].mean() - sim["target"].mean(), len(imp), int(imp[kolom_num].isna().sum().sum()))

    # 4. Multikolinearitas
    mentah = _Xtr[["radius_mean", "perimeter_mean", "area_mean", "compactness_mean"]]
    mitigasi = pd.DataFrame(
        StandardScaler().fit_transform(mentah.drop(columns=["radius_mean", "perimeter_mean"])),
        columns=["area_mean", "compactness_mean"],
    )
    hasil[4] = (hitung_vif(mentah), hitung_vif(mitigasi))

    # 5. Ketidakseimbangan kelas
    p1 = DecisionTreeClassifier(random_state=SEED).fit(_Xtr, _ytr).predict(_Xte)
    p2 = DecisionTreeClassifier(class_weight="balanced", random_state=SEED).fit(_Xtr, _ytr).predict(_Xte)
    hasil[5] = ((y == 0).sum() / (y == 1).sum(), accuracy_score(_yte, p1), f1_score(_yte, p1), accuracy_score(_yte, p2), f1_score(_yte, p2))

    # 6. Pearson vs Mutual Information
    pear = _Xtr.apply(lambda k: abs(k.corr(_ytr)))
    mi = mutual_info_classif(_Xtr, _ytr, random_state=SEED)
    hasil[6] = pd.DataFrame({"Fitur": _Xtr.columns, "Pearson |r|": pear.values, "Mutual Information": mi}).sort_values("Mutual Information", ascending=False)

    # 7. Fitur identitas
    dt_id = DecisionTreeClassifier(random_state=SEED).fit(_df.loc[_Xtr.index].drop(columns=["diagnosis", "target"]), _ytr)
    imp_id = dt_id.feature_importances_[list(dt_id.feature_names_in_).index("id")]
    hasil[7] = (_df["id"].nunique() / len(_df), imp_id)

    # 8. Masking effect
    z = np.abs((_Xtr["area_worst"] - _Xtr["area_worst"].mean()) / _Xtr["area_worst"].std(ddof=0))
    hasil[8] = (int((z > 3).sum()), int((np.abs(skor_mod_z(_Xtr["area_worst"])) > 3.5).sum()))

    # 9. Multimodalitas
    hasil[9] = (
        _df["concave_points_mean"].mean(),
        _df.loc[_df.target == 0, "concave_points_mean"].mean(),
        _df.loc[_df.target == 1, "concave_points_mean"].mean(),
    )

    # 10. Outlier valid
    q1, q3 = _Xtr["area_worst"].quantile(0.25), _Xtr["area_worst"].quantile(0.75)
    out = _Xtr["area_worst"] > q3 + 1.5 * (q3 - q1)
    hasil[10] = (int(out.sum()), _ytr[out].mean(), q3 + 1.5 * (q3 - q1))
    return hasil


MASALAH = {
    1: ("Kebocoran data (data leakage)",
        "Menghitung statistik (mean, std) sebelum membagi data membuat informasi data uji ikut 'bocor' ke proses latih, sehingga evaluasi bisa terlalu optimis.",
        "Membandingkan akurasi prosedur yang bocor dengan prosedur Pipeline (scaler hanya belajar dari data latih).",
        "StandardScaler harus di-fit hanya pada data latih. Pipeline sudah dipakai pada model utama."),
    2: ("Penskalaan pada data menceng (skewed)",
        "StandardScaler hanya menggeser dan menskalakan, tidak mengubah bentuk distribusi. Fitur seperti area_se tetap menceng.",
        "Menghitung koefisien kemencengan (skewness) sebelum dan sesudah transformasi Yeo-Johnson.",
        "Standardisasi tetap dipakai untuk Logistic Regression dan PCA. Yeo-Johnson bersifat opsional."),
    3: ("Menghapus baris kosong secara membabi buta",
        "Jika data hilang tidak acak, dropna() dapat menggeser proporsi kelas dan membuang pasien berisiko tinggi.",
        "Mensimulasikan data hilang pada pasien dengan area_worst besar, lalu membandingkan dropna dengan imputasi KNN.",
        "Dataset asli tidak punya nilai kosong, jadi imputasi tidak perlu diterapkan. Bagian ini hanya simulasi."),
    4: ("Multikolinearitas antarfitur",
        "Radius, perimeter, dan area saling terkait secara matematis sehingga korelasinya mendekati sempurna dan membuat koefisien model tidak stabil.",
        "Menghitung Variance Inflation Factor (VIF). Nilai di atas 5-10 menandakan multikolinearitas.",
        "Pemeriksaan korelasi relevan. Fitur tidak otomatis dihapus; PCA membantu merangkum informasinya."),
    5: ("Paradoks akurasi pada kelas tidak seimbang",
        "Akurasi saja bisa menyembunyikan kegagalan mendeteksi kelas minoritas (ganas).",
        "Menghitung rasio ketidakseimbangan dan membandingkan akurasi dengan F1-score, dengan dan tanpa class_weight='balanced'.",
        "Rasio 357 : 212 tergolong ringan. Cukup gunakan stratify serta precision, recall, F1, dan confusion matrix."),
    6: ("Bias linearitas korelasi Pearson",
        "Pearson hanya menangkap hubungan garis lurus, sehingga hubungan non-linear bisa terlewat.",
        "Membandingkan |r| Pearson dengan Mutual Information terhadap diagnosis.",
        "Pearson cocok untuk eksplorasi awal. Mutual Information dapat melengkapi bila diduga ada hubungan non-linear."),
    7: ("Fitur identitas berkardinalitas tinggi",
        "Kolom ID yang unik di setiap baris bisa disangka prediktor kuat dan memicu overfitting pada model pohon.",
        "Menghitung uniqueness ratio dan feature importance kolom id.",
        "Kolom ID wajib dikeluarkan dari fitur. Model ini hanya memakai 30 fitur numerik."),
    8: ("Masking effect pada deteksi outlier Z-score",
        "Mean dan standar deviasi sendiri terpengaruh nilai ekstrem, sehingga Z-score klasik bisa melewatkan banyak outlier.",
        "Membandingkan jumlah outlier area_worst dari Z-score klasik (|z| > 3) dengan Modified Z-score berbasis MAD (> 3,5).",
        "Deteksi dipakai untuk eksplorasi. Nilai ekstrem pada data medis bisa tetap valid, jadi jangan dihapus tanpa bukti kesalahan."),
    9: ("Multimodalitas fitur (subpopulasi tersembunyi)",
        "Rata-rata global bisa menyesatkan jika data sebenarnya terdiri dari beberapa kelompok.",
        "Membandingkan distribusi (KDE) concave_points_mean pada kelompok jinak dan ganas.",
        "Dipakai sebagai analisis deskriptif, bukan bukti medis atau sebab-akibat."),
    10: ("Menghapus outlier yang sebenarnya valid",
         "Nilai ekstrem pada kasus anomali jarang justru bisa menjadi sinyal utama (true positive).",
         "Menghitung proporsi kelas ganas pada baris outlier area_worst (batas IQR 1,5×).",
         "Outlier dipertahankan. Catatan: 100% dari kelompok outlier ini ganas, bukan berarti 100% pasien ganas adalah outlier."),
}


def halaman_eda():
    st.title("📊 Eksplorasi Data (EDA) — 10 Masalah Kritis")
    st.caption("Pekan 4 (Bagian 1) · Pengujian risiko teknis sebelum pemodelan. Seluruh metrik dihitung langsung dari dataset.")
    hasil = eda_hitung(df, X_tr, X_te, y_tr, y_te)
    nomor = st.selectbox("Pilih masalah kritis EDA", list(MASALAH), format_func=lambda n: f"{n}. {MASALAH[n][0]}")
    judul, akar, metode, wdbc = MASALAH[nomor]

    st.markdown(f"### {nomor}. {judul}")
    c1, c2 = st.columns(2)
    c1.markdown(f'<div class="langkah"><b>Akar masalah</b><br>{akar}</div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="langkah"><b>Cara memeriksa</b><br>{metode}</div>', unsafe_allow_html=True)

    st.markdown("#### Hasil pada dataset")
    r = hasil[nomor]

    if nomor == 1:
        baris_kartu([
            ("Sebelum (bocor)", f"{r[0]*100:.2f}%", "akurasi data uji", "pink"),
            ("Sesudah (Pipeline)", f"{r[1]*100:.2f}%", "akurasi data uji", "biru"),
        ])
    elif nomor == 2:
        baris_kartu([
            ("Skewness awal", f"{r[0]:.3f}", "area_se", "ungu"),
            ("Setelah StandardScaler", f"{r[1]:.3f}", "tidak berubah", "pink"),
            ("Setelah Yeo-Johnson", f"{r[2]:.3f}", "mendekati simetris", "biru"),
        ])
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
        sns.histplot(r[3], kde=True, color=PINK, ax=axes[0])
        axes[0].set_title("Setelah StandardScaler")
        sns.histplot(r[4], kde=True, color=BLUE, ax=axes[1])
        axes[1].set_title("Setelah Yeo-Johnson")
        tampil(fig)
    elif nomor == 3:
        baris_kartu([
            ("Sampel awal", r[0], "", "ungu"),
            ("Setelah dropna", r[1], f"geser rasio ganas {r[2]:+.4f}", "pink"),
            ("Setelah imputasi KNN", r[3], f"nilai kosong tersisa: {r[4]}", "biru"),
        ])
    elif nomor == 4:
        a, b = st.columns(2)
        a.markdown("**Sebelum mitigasi**")
        a.dataframe(r[0].round(3), use_container_width=True, hide_index=True)
        b.markdown("**Sesudah mitigasi** (radius & perimeter dibuang)")
        b.dataframe(r[1].round(3), use_container_width=True, hide_index=True)
    elif nomor == 5:
        baris_kartu([
            ("Rasio jinak : ganas", f"{r[0]:.2f} : 1", "ketidakseimbangan ringan", "ungu"),
            ("Decision Tree biasa", f"{r[1]*100:.2f}%", f"F1 = {r[2]:.4f}", "biru"),
            ("Class weight balanced", f"{r[3]*100:.2f}%", f"F1 = {r[4]:.4f}", "pink"),
        ])
    elif nomor == 6:
        top = r.head(10)
        st.dataframe(top.round(4), use_container_width=True, hide_index=True)
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(data=top, y="Fitur", x="Mutual Information", color=PINK, ax=ax)
        ax.set_title("10 fitur teratas berdasarkan Mutual Information")
        tampil(fig)
    elif nomor == 7:
        baris_kartu([
            ("Uniqueness ratio ID", f"{r[0]:.4f}", "1,0 = unik di setiap baris", "ungu"),
            ("Importance kolom ID", f"{r[1]*100:.2f}%", "pada Decision Tree", "pink"),
        ])
    elif nomor == 8:
        baris_kartu([
            ("Z-score klasik", f"{r[0]} outlier", "|z| > 3", "pink"),
            ("Modified Z-score (MAD)", f"{r[1]} outlier", "> 3,5", "biru"),
        ])
    elif nomor == 9:
        baris_kartu([
            ("Rata-rata global", f"{r[0]:.4f}", "menyesatkan", "ungu"),
            ("Jinak", f"{r[1]:.4f}", "", "biru"),
            ("Ganas", f"{r[2]:.4f}", "", "pink"),
        ])
        fig, ax = plt.subplots(figsize=(8, 3.8))
        sns.kdeplot(data=df, x="concave_points_mean", hue="diagnosis", common_norm=False, palette=WARNA, fill=True, alpha=0.35, ax=ax)
        ax.set_title("Distribusi concave_points_mean berdasarkan diagnosis")
        tampil(fig)
    elif nomor == 10:
        baris_kartu([
            ("Outlier area_worst", f"{r[0]} baris", f"batas atas IQR = {r[2]:.1f}", "ungu"),
            ("Proporsi ganas pada outlier", f"{r[1]*100:.2f}%", "sinyal penting", "pink"),
        ])
        st.warning("Menghapus outlier ini akan menghilangkan sinyal diagnostik kasus ganas.")

    st.markdown(f'<div class="callout"><div class="label">Penerapan pada Dataset WDBC</div><div class="isi">{wdbc}</div></div>', unsafe_allow_html=True)


# ============================================================
# HALAMAN 4: REDUKSI DIMENSI (PCA) (PEKAN 4 bagian 2)
# ============================================================
@st.cache_data
def pca_hitung(_Xtr, _ytr, _Xte, _yte):
    scaler = StandardScaler()
    Ztr, Zte = scaler.fit_transform(_Xtr), scaler.transform(_Xte)
    pca_full = PCA().fit(Ztr)
    return Ztr, Zte, pca_full


def evaluasi_pca(k):
    langkah = [("scaler", StandardScaler())]
    if k is not None:
        langkah.append(("pca", PCA(n_components=k)))
    langkah.append(("clf", LogisticRegression(max_iter=1000, random_state=SEED)))
    m = Pipeline(langkah)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_acc = cross_val_score(m, X_tr, y_tr, cv=cv, scoring="accuracy").mean()
    m.fit(X_tr, y_tr)
    p, pr = m.predict(X_te), m.predict_proba(X_te)[:, 1]
    return {
        "Akurasi (%)": accuracy_score(y_te, p) * 100,
        "Precision (%)": precision_score(y_te, p, zero_division=0) * 100,
        "Recall (%)": recall_score(y_te, p, zero_division=0) * 100,
        "F1-score (%)": f1_score(y_te, p, zero_division=0) * 100,
        "AUC (%)": roc_auc_score(y_te, pr) * 100,
        "CV 5-fold (%)": cv_acc * 100,
    }


@st.cache_data
def tabel_pca():
    n95 = int(np.argmax(np.cumsum(PCA().fit(StandardScaler().fit_transform(X_tr)).explained_variance_ratio_) >= 0.95) + 1)
    baris = [{"Konfigurasi": "Tanpa PCA", "Jumlah fitur": 30, **evaluasi_pca(None)}]
    for k in [2, 3, 5, 7, 10]:
        baris.append({"Konfigurasi": f"PCA {k} komponen", "Jumlah fitur": k, **evaluasi_pca(k)})
    baris.append({"Konfigurasi": "PCA ≥95% variansi", "Jumlah fitur": n95, **evaluasi_pca(0.95)})
    return pd.DataFrame(baris)


def halaman_pca():
    st.title("📉 Reduksi Dimensi (PCA)")
    st.caption("Pekan 4 (Bagian 2) · Meringkas 30 fitur berkorelasi tinggi menjadi komponen utama tanpa kehilangan banyak informasi.")
    Ztr, Zte, pca_full = pca_hitung(X_tr, y_tr, X_te, y_te)
    eig, ev = pca_full.explained_variance_, pca_full.explained_variance_ratio_
    kum = np.cumsum(ev)
    t1, t2, t3, t4, t5 = st.tabs(["📐 Variansi", "🧭 Loading", "🎯 Visual 2D", "🤖 Perbandingan Model", "🔁 Rekonstruksi"])

    with t1:
        n = {t: int(np.argmax(kum >= t) + 1) for t in [0.90, 0.95, 0.99]}
        baris_kartu([
            ("Eigenvalue > 1", int((eig > 1).sum()), "komponen (kriteria Kaiser)", "biru"),
            ("Variansi ≥ 90%", n[0.90], "komponen", "pink"),
            ("Variansi ≥ 95%", n[0.95], "komponen", "ungu"),
            ("Variansi ≥ 99%", n[0.99], "komponen", "biru"),
        ])
        tab = pd.DataFrame({"Komponen": [f"PC{i}" for i in range(1, 31)], "Eigenvalue": eig, "Variansi (%)": ev * 100, "Kumulatif (%)": kum * 100})
        st.dataframe(tab.head(10).round(2), use_container_width=True, hide_index=True)

        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        k = np.arange(1, 31)
        ax[0].plot(k, eig, marker="o", color=BLUE)
        ax[0].axhline(1, color=PINK, ls="--", label="Kaiser: eigenvalue = 1")
        ax[0].set_title("Scree Plot")
        ax[0].set_xlabel("Komponen")
        ax[0].set_ylabel("Eigenvalue")
        ax[0].legend()

        ax[1].plot(k, kum * 100, marker=".", color=BLUE)
        for batas, warna in [(90, LAV), (95, PINK), (99, "#8FD3C0")]:
            ax[1].axhline(batas, color=warna, ls="--", label=f"{batas}%")
        ax[1].set_title("Variansi Kumulatif PCA")
        ax[1].set_xlabel("Jumlah komponen")
        ax[1].set_ylabel("Variansi kumulatif (%)")
        ax[1].set_ylim(0, 102)
        ax[1].legend()
        tampil(fig)
        st.info("Sepuluh komponen utama sudah mempertahankan sekitar 95% variansi dari 30 fitur asli.")

    with t2:
        load = pd.DataFrame(pca_full.components_[:2].T, index=FITUR, columns=["PC1", "PC2"])
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for ax, pc, warna in zip(axes, ["PC1", "PC2"], [BLUE, PINK]):
            load[pc].sort_values(key=np.abs).tail(10).plot(kind="barh", ax=ax, color=warna)
            ax.set_title(f"10 loading terbesar - {pc}")
            ax.set_xlabel("Nilai loading")
        tampil(fig)
        st.caption("Loading menunjukkan kontribusi tiap fitur asli pada komponen utama.")

    with t3:
        p2 = PCA(n_components=2).fit(Ztr)
        P = p2.transform(Ztr)
        fig, ax = plt.subplots(figsize=(7.5, 5.6))
        for lab, nama in [(0, "Benign"), (1, "Malignant")]:
            m = y_tr.to_numpy() == lab
            ax.scatter(P[m, 0], P[m, 1], label=nama, alpha=0.7, s=28, c=WARNA[lab])
        ax.set_xlabel(f"PC1 ({p2.explained_variance_ratio_[0]*100:.2f}%)")
        ax.set_ylabel(f"PC2 ({p2.explained_variance_ratio_[1]*100:.2f}%)")
        ax.set_title("Visualisasi PCA 2D - Data Latih")
        ax.legend()
        tampil(fig)

    with t4:
        st.markdown("#### Logistic Regression tanpa PCA vs dengan PCA")
        hasil = tabel_pca()
        st.dataframe(hasil.round(2).set_index("Konfigurasi"), use_container_width=True)
        st.markdown("#### 🎚️ Simulasi jumlah komponen PCA")
        k = st.slider("Jumlah komponen PCA", 1, 30, 5)
        r = evaluasi_pca(k)
        baris_kartu([
            ("Akurasi", f"{r['Akurasi (%)']:.2f}%", f"{k} komponen", "biru"),
            ("Recall (ganas)", f"{r['Recall (%)']:.2f}%", "prioritas medis", "pink"),
            ("F1-score", f"{r['F1-score (%)']:.2f}%", "", "ungu"),
            ("AUC", f"{r['AUC (%)']:.2f}%", "", "biru"),
        ])

    with t5:
        baris = []
        for k in [1, 2, 3, 5, 7, 10, 15, 30]:
            p = PCA(n_components=k).fit(Ztr)
            mse = np.mean((Zte - p.inverse_transform(p.transform(Zte))) ** 2)
            baris.append({"Jumlah komponen": k, "Variansi kumulatif (%)": p.explained_variance_ratio_.sum() * 100, "Reconstruction MSE": mse})
        rek = pd.DataFrame(baris)
        c1, c2 = st.columns([2, 3])
        c1.dataframe(rek.round(4), use_container_width=True, hide_index=True)
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.plot(rek["Jumlah komponen"], rek["Reconstruction MSE"], marker="o", color=PINK)
        ax.set_title("Error rekonstruksi vs jumlah komponen")
        ax.set_xlabel("Jumlah komponen")
        ax.set_ylabel("MSE")
        with c2:
            tampil(fig)


# ============================================================
# HALAMAN 5: OPTIMASI & MODELLING (PEKAN 2 & PEKAN 5)
# ============================================================
def halaman_modelling():
    st.title("⚙️ Optimasi L-BFGS & Evaluasi Model")
    st.caption("Pekan 2 & Pekan 5 · Pelatihan Logistic Regression (solver L-BFGS) dengan Pipeline StandardScaler.")

    st.markdown(
        "**L-BFGS** (*Limited-memory Broyden–Fletcher–Goldfarb–Shanno*) adalah algoritma optimasi berbasis gradien orde-dua "
        "yang mencari bobot parameter optimal untuk meminimalkan *log-loss* pada klasifikasi biner. "
        "Fitur terlebih dahulu distandarkan menggunakan `StandardScaler` di dalam `Pipeline`."
    )

    lr = model.named_steps["logistic_regression"]
    baris_kartu([
        ("Data latih", len(X_tr), "80% data", "biru"),
        ("Data uji", len(X_te), "20% data (stratify)", "pink"),
        ("Solver optimasi", "L-BFGS", f"max_iter = {lr.max_iter}", "ungu"),
        ("Iterasi konvergen", int(lr.n_iter_[0]), "langkah iterasi", "biru"),
    ])

    st.markdown("### 1. Perbandingan Baseline vs Logistic Regression (L-BFGS)")
    base = DummyClassifier(strategy="prior").fit(X_tr, y_tr)
    tabel = pd.DataFrame([
        {"Model / Kondisi": "Baseline (DummyClassifier)", **metrik(y_te, base.predict(X_te), base.predict_proba(X_te))},
        {"Model / Kondisi": "Logistic Regression (L-BFGS)", **M_UTAMA},
    ]).set_index("Model / Kondisi")
    st.dataframe(tabel.round(4), use_container_width=True)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    tabel[["Accuracy", "Precision", "Recall", "F1-score"]].T.plot(kind="bar", ax=ax, color=[LAV, BLUE], rot=0, width=0.7)
    ax.set_ylabel("Nilai")
    ax.set_ylim(0, 1.08)
    ax.set_title("Perbandingan Metrik Evaluasi pada Data Uji")
    ax.legend(title="")
    tampil(fig)

    st.markdown("### 2. Laporan Klasifikasi & Confusion Matrix")
    c1, c2 = st.columns([3, 2])
    with c1:
        lap = pd.DataFrame(classification_report(y_te, pred_te, target_names=list(NAMA_KELAS.values()), output_dict=True)).T
        st.dataframe(lap.round(4), use_container_width=True)
        with st.expander("Penjelasan arti setiap metrik evaluasi"):
            st.markdown(
                "- **Accuracy**: proporsi seluruh prediksi yang benar.\n"
                "- **Precision**: ketepatan prediksi kelas ganas (seberapa sedikit *false positive*).\n"
                "- **Recall**: proporsi kasus ganas aktual yang berhasil terdeteksi (meminimalkan *false negative*).\n"
                "- **F1-score**: rata-rata harmonik antara Precision dan Recall.\n"
                "- **Log loss**: mengukur kalibrasi probabilitas prediksi (semakin kecil semakin baik)."
            )
    with c2:
        tampil(gambar_confusion(confusion_matrix(y_te, pred_te), "Confusion Matrix - L-BFGS"))


# ============================================================
# HALAMAN 6: PREDIKSI SATU PASIEN (PEKAN 5)
# ============================================================
def isi_contoh():
    pilihan = st.session_state["mulai_dari"]
    if pilihan.startswith("Contoh pasien jinak"):
        baris = X_te[y_te == 0].iloc[0]
    elif pilihan.startswith("Contoh pasien ganas"):
        baris = X_te[y_te == 1].iloc[0]
    else:
        baris = df[FITUR].median()
    for f in FITUR:
        st.session_state[f"in_{f}"] = float(round(baris[f], 5))


def hasil_prediksi_html(p_ganas):
    ganas = p_ganas >= 0.5
    kelas = "ganas" if ganas else "jinak"
    judul = "Prediksi: GANAS (Malignant)" if ganas else "Prediksi: JINAK (Benign)"
    ikon = "🌷" if ganas else "🌼"
    pesan = "Model memprediksi tumor ini tergolong <b>ganas (Malignant)</b>." if ganas else "Model memprediksi tumor ini tergolong <b>jinak (Benign)</b>."
    return (
        f'<div class="hasil {kelas}"><h2>{ikon} {judul}</h2><div>{pesan}</div></div>'
        f'<div>Probabilitas jinak (Benign): <b>{(1-p_ganas)*100:.1f}%</b></div>'
        f'<div class="bar"><div style="width:{(1-p_ganas)*100:.1f}%;background:{BLUE}"></div></div>'
        f'<div>Probabilitas ganas (Malignant): <b>{p_ganas*100:.1f}%</b></div>'
        f'<div class="bar"><div style="width:{p_ganas*100:.1f}%;background:{PINK}"></div></div>'
    )


def halaman_prediksi_satu():
    st.title("🩺 Prediksi Satu Pasien")
    st.caption("Pekan 5 · Simulasi prediksi diagnosis menggunakan model Logistic Regression (StandardScaler + L-BFGS).")

    baris_kartu([
        ("Accuracy", f"{M_UTAMA['Accuracy']*100:.2f}%", "data uji", "biru"),
        ("Precision", f"{M_UTAMA['Precision']*100:.2f}%", "kelas ganas", "pink"),
        ("Recall", f"{M_UTAMA['Recall']*100:.2f}%", "kelas ganas", "ungu"),
        ("F1-score", f"{M_UTAMA['F1-score']*100:.2f}%", "keseimbangan", "biru"),
    ])
    st.write("")

    for f in FITUR:
        st.session_state.setdefault(f"in_{f}", float(round(df[f].median(), 5)))

    st.selectbox(
        "Isi otomatis dari data contoh",
        ["Nilai tengah (median) dataset", "Contoh pasien jinak (dari data uji)", "Contoh pasien ganas (dari data uji)"],
        key="mulai_dari",
        on_change=isi_contoh,
        help="Pilih contoh agar 30 kotak input terisi otomatis, lalu sesuaikan angkanya jika diperlukan.",
    )
    st.caption("Semua 30 fitur sudah terisi nilai awal. Buka panel di bawah untuk mengubah angka, atau langsung tekan tombol **Prediksi**.")

    nilai = {}
    for kolom, (bentuk, nama) in zip(st.columns(3), BENTUK.items()):
        with kolom:
            with st.expander(f"{nama}", expanded=False):
                for f in [x for x in FITUR if x.endswith(f"_{bentuk}")]:
                    kar = ARTI[f.rsplit("_", 1)[0]]
                    step = float(f"{max(df[f].std() / 10, 1e-5):.1g}")
                    nilai[f] = st.number_input(kar[0], key=f"in_{f}", min_value=0.0, format="%.5f", step=step, help=kar[1])

    st.write("")
    if st.button("🔮 Prediksi Diagnosis", type="primary"):
        baris = pd.DataFrame([[nilai[f] for f in FITUR]], columns=FITUR)
        p = float(model.predict_proba(baris)[0, 1])
        st.markdown(hasil_prediksi_html(p), unsafe_allow_html=True)
        st.caption("⚠️ Hasil ini hanya contoh penerapan pembelajaran mesin, bukan alat diagnosis medis.")


# ============================================================
# HALAMAN 7: PREDIKSI MASSAL (CSV) (PEKAN 5)
# ============================================================
def halaman_prediksi_massal():
    st.title("📁 Prediksi Massal (CSV)")
    st.caption("Pekan 5 · Unggah file CSV atau wdbc.data untuk memprediksi banyak sampel pasien sekaligus.")

    st.markdown(
        "Unggah file **CSV** yang berisi 30 kolom fitur (`radius_mean`, `texture_mean`, dst.). "
        "Kolom `id` dan `diagnosis` boleh disertakan dan akan otomatis dipertahankan sebagai referensi. "
        "File `wdbc.data` asli tanpa header juga dapat langsung diunggah."
    )

    contoh = X_te.head(5)
    st.download_button(
        "⬇️ Unduh contoh file CSV (5 pasien)",
        contoh.to_csv(index=False).encode("utf-8"),
        "contoh_pasien.csv",
        "text/csv",
    )

    up = st.file_uploader("Pilih file CSV / DATA", type=["csv", "data", "txt"])
    if up is not None:
        try:
            data = pd.read_csv(up)
            if not set(FITUR).issubset(data.columns):
                up.seek(0)
                data = pd.read_csv(up, header=None)
                if data.shape[1] == 32:
                    data.columns = KOLOM

            if not set(FITUR).issubset(data.columns):
                st.error("Kolom fitur tidak lengkap. Pastikan tersedia 30 kolom fitur dengan nama yang sesuai.")
            else:
                X_new = data[FITUR].apply(pd.to_numeric, errors="coerce")
                if X_new.isna().any().any():
                    st.error("Ditemukan nilai kosong atau bukan angka pada file. Mohon periksa kembali.")
                else:
                    p = model.predict_proba(X_new)[:, 1]
                    out = data.copy()
                    out["Prediksi"] = np.where(p >= 0.5, "Malignant (Ganas)", "Benign (Jinak)")
                    out["Probabilitas ganas (%)"] = (p * 100).round(2)

                    baris_kartu([
                        ("Total sampel", len(out), "baris diproses", "ungu"),
                        ("Prediksi Jinak", int((p < 0.5).sum()), "Benign", "biru"),
                        ("Prediksi Ganas", int((p >= 0.5).sum()), "Malignant", "pink"),
                    ])
                    st.write("")
                    tampil_kolom = [c for c in ["id", "diagnosis"] if c in out.columns] + ["Prediksi", "Probabilitas ganas (%)"]
                    st.dataframe(out[tampil_kolom], use_container_width=True)
                    st.download_button(
                        "⬇️ Unduh hasil prediksi (.csv)",
                        out.to_csv(index=False).encode("utf-8"),
                        "hasil_prediksi_wdbc.csv",
                        "text/csv",
                    )
        except Exception as e:
            st.error(f"File tidak dapat dibaca: {e}")


# ============================================================
# HALAMAN 8: KESIMPULAN & SARAN
# ============================================================
def halaman_kesimpulan():
    st.title("✅ Kesimpulan & Saran")
    st.caption("Rangkuman hasil evaluasi tugas Pekan 1 hingga Pekan 5 serta rekomendasi pengembangan.")

    st.markdown("### Kesimpulan")
    st.markdown(
        f"1. **Kualitas Data (Pekan 1):** Dataset WDBC memiliki **{len(df)} sampel** dan **30 fitur numerik** tanpa *missing value* maupun duplikasi data, "
        "dengan distribusi 357 jinak (62,74%) dan 212 ganas (37,26%).\n"
        f"2. **Optimasi Model (Pekan 2 & 5):** Pipeline `StandardScaler + LogisticRegression(solver='lbfgs')` mencapai akurasi uji **{M_UTAMA['Accuracy']*100:.2f}%**, "
        f"precision **{M_UTAMA['Precision']*100:.2f}%**, recall **{M_UTAMA['Recall']*100:.2f}%**, dan F1-score **{M_UTAMA['F1-score']*100:.2f}%**.\n"
        "3. **Kesiapan EDA & Reduksi Dimensi (Pekan 4):** Pengujian 10 masalah kritis EDA memastikan pemodelan bebas dari *data leakage* dan fitur identitas `id`. "
        "Dengan PCA, **10 komponen utama** sudah mampu mempertahankan **≥95% variansi** informasi dari 30 fitur asli."
    )

    st.markdown("### Saran Pengembangan")
    st.markdown(
        "- **Penyetelan Threshold Probabilitas:** Pada implementasi skrining medis nyata, ambang batas prediksi ganas dapat diturunkan (misalnya dari `0.50` ke `0.35`) untuk meningkatkan **Recall** agar kasus ganas tidak terlewat.\n"
        "- **Eksplorasi Model Pembanding:** Dapat dibandingkan dengan algoritma non-linear seperti *Support Vector Machine (RBF)* atau *Random Forest* menggunakan skema validasi silang yang sama."
    )

    st.info("⚠️ **Catatan Akademik:** Aplikasi ini dibuat untuk memenuhi tugas mata kuliah Machine Learning dan bukan merupakan perangkat diagnosis medis klinis.")


# ---------- 4. NAVIGASI MULTIPAGE TERKATEGORI (SIDEBAR) ----------
pg = st.navigation({
    "Pengantar": [
        st.Page(halaman_beranda, title="Beranda", icon="🏠", default=True),
        st.Page(halaman_dataset, title="Tentang Dataset", icon="📄"),
        st.Page(halaman_eda, title="Eksplorasi Data (EDA)", icon="📊"),
    ],
    "Pengolahan & Model": [
        st.Page(halaman_pca, title="Reduksi Dimensi (PCA)", icon="📉"),
        st.Page(halaman_modelling, title="Optimasi L-BFGS & Evaluasi", icon="⚙️"),
    ],
    "Penerapan": [
        st.Page(halaman_prediksi_satu, title="Prediksi Satu Pasien", icon="🩺"),
        st.Page(halaman_prediksi_massal, title="Prediksi Massal (CSV)", icon="📁"),
        st.Page(halaman_kesimpulan, title="Kesimpulan & Saran", icon="✅"),
    ],
})

# Blok informasi kelompok di bagian bawah sidebar
with st.sidebar:
    st.markdown("---")
    st.caption(
        "**Tugas Machine Learning**  \n"
        "Klasifikasi Tumor Payudara — WDBC  \n"
        "Kelas 05TPLP013 · Universitas Pamulang"
    )
    st.markdown(
        "<div style='font-size:0.83rem; color:#3D4A66; line-height:1.55;'>"
        "<b>Disusun oleh Kelompok 2:</b><br>"
        "• Adelya Revalina (241011403324)<br>"
        "• Risma Yanti (241011401593)<br>"
        "• Salma Maulida Al Khansa (241011402287)<br><br>"
        "<span style='color:#7C89A6; font-size:0.78rem;'>Dosen: Farizi Ilham, M.Kom.</span>"
        "</div>",
        unsafe_allow_html=True,
    )

pg.run()