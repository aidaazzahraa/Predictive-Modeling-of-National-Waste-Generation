
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
from pathlib import Path

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Timbulan Sampah Nasional",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS adaptif ke tema terang/gelap
st.markdown("""
<style>
/* 🌞 Default (Light Mode) */
:root {
  --text-color: #111111;
  --bg-color: #ffffff;
  --metric-color: #000000;
}

/* 🌚 Dark Mode (deteksi otomatis dari preferensi sistem/browser) */
@media (prefers-color-scheme: dark) {
  :root {
    --text-color: #ffffff;
    --bg-color: #0e1117;
    --metric-color: #ffffff;
  }
}

/* Terapkan ke body utama */
body, .stApp {
  background-color: var(--bg-color);
  color: var(--text-color);
}

/* Pastikan semua teks Streamlit ikuti warna dinamis */
h1, h2, h3, h4, h5, h6, p, span, div, label {
  color: var(--text-color) !important;
}

/* 🌟 Metric Text agar tetap kebaca di semua tema */
[data-testid="stMetricValue"] {
  color: var(--metric-color) !important;
  text-shadow: 0 0 3px rgba(0,0,0,0.3);
}

/* Label dan delta metric */
[data-testid="stMetricLabel"], [data-testid="stMetricDelta"] {
  color: var(--metric-color) !important;
}

/* Jika latar terang, beri sedikit shadow agar teks tetap tajam */
@media (prefers-color-scheme: light) {
  [data-testid="stMetricValue"] {
    text-shadow: 0 0 2px rgba(255,255,255,0.7);
  }
}
</style>
""", unsafe_allow_html=True)

import os

# Load model dan data dengan path relatif
@st.cache_resource
def load_model_and_data():
    base_path = os.path.dirname(__file__)
    model_path = os.path.join(base_path, "best_model_linreg_log.pkl")
    data_path = os.path.join(base_path, "app_data.pkl")

    model = joblib.load(model_path)
    data = joblib.load(data_path)
    return model, data

try:
    model, app_data = load_model_and_data()
    df_strict = app_data['df_strict']
    use_df_log = app_data['use_df_log']
    features = app_data['features']
    df_eval = app_data['df_eval']
    df_eval_log = app_data['df_eval_log']
except Exception as e:
    st.error(f"Error loading model/data: {e}")
    st.stop()

# Header
st.markdown('<h2 class="main-header">♻️ Sistem Prediksi Timbulan Sampah Nasional</h2>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Berbasis Data SIPSN KLHK dengan Algoritma Machine Learning</p>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/recycle-sign.png", width=100)
    st.title("📊 Navigation")

    menu = st.radio(
        "Pilih Menu:",
        ["🏠 Dashboard", "📈 Analisis Per Provinsi", "🔮 Prediksi Custom",
         "📊 Perbandingan Model", "📉 Trend Analysis", "ℹ️ About"]
    )

    st.markdown("---")
    st.markdown("### ⚙️ Filter Data")

    # Filter tahun
    available_years = sorted(df_strict['Tahun'].dropna().unique().tolist())
    selected_years = st.multiselect(
        "Pilih Tahun:",
        available_years,
        default=available_years[-3:] if len(available_years) >= 3 else available_years
    )

# ==================== MENU 1: DASHBOARD ====================
if menu == "🏠 Dashboard":
    # ======== Judul Halaman ========
    st.markdown("""
        <div style="font-size:28px; font-weight:600; color:#28a745; display:flex; align-items:center; gap:8px;">
            📊 Dashboard Overview
        </div>
        <hr style="margin-top:5px; margin-bottom:15px; border: 1px solid #333;">
    """, unsafe_allow_html=True)

    # ======== Styling Metric ========
    st.markdown("""
        <style>
        [data-testid="stMetricValue"] {
            font-size: 28px;
            font-weight: 600;
            color: #FFFFFF;
            white-space: nowrap;
        }
        [data-testid="stMetricLabel"] {
            font-size: 15px;
            color: #AAAAAA;
        }
        [data-testid="stMetricDelta"] {
            font-size: 13px;
        }
        </style>
    """, unsafe_allow_html=True)

    # ======== Data Tahun Terbaru ========
    latest_year = df_strict['Tahun'].max()
    latest_data = df_strict[df_strict['Tahun'] == latest_year]

    # ======== Layout kolom Metric ========
    col1, col2, col3, col4 = st.columns([2, 2, 1.5, 1])

    # ======== Metric 1: Total Timbulan ========
    with col1:
        total_timbulan = latest_data['A'].sum()
        st.metric(
            label="Total Timbulan Sampah",
            value=f"{total_timbulan:,.0f} ton",
            delta=f"{latest_year}"
        )

    # ======== Metric 2: Total Sampah Terkelola ========
    with col2:
        total_managed = latest_data['Managed'].sum()
        percent_managed = (total_managed / total_timbulan * 100)
        st.metric(
            label="Total Sampah Terkelola",
            value=f"{total_managed:,.0f} ton",
            delta=f"{percent_managed:.1f}%",
            delta_color="normal"
        )

    # ======== Metric 3: Rata-rata Recycle Rate ========
    with col3:
        avg_recycle = latest_data['RecycleRate'].mean()
        st.metric(
            label="Rata-rata Recycle Rate",
            value=f"{avg_recycle:.2f}%",
            delta_color="off"
        )

    # ======== Metric 4: Jumlah Kabupaten/Kota ========
    with col4:
        n_regions = len(latest_data)
        st.metric(
            label="Jumlah Kabupaten/Kota",
            value=f"{n_regions}",
            delta_color="off"
        )

    # ======== Garis pemisah ========
    st.markdown("---")

    # ======== Bagian 1: Grafik Trend Nasional ========
    col1, col2 = st.columns(2)

    # ---- Grafik 1: Trend Timbulan Nasional ----
    with col1:
        st.markdown("### 📈 Trend Timbulan Sampah Nasional")
        yearly_trend = df_strict.groupby('Tahun')['A'].sum().reset_index()

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=yearly_trend['Tahun'],
            y=yearly_trend['A'],
            mode='lines+markers',
            name='Timbulan Sampah',
            line=dict(color='#1f77b4', width=3),
            marker=dict(size=9)
        ))
        fig.update_layout(
            title="Total Timbulan Sampah per Tahun",
            xaxis_title="Tahun",
            yaxis_title="Total Timbulan (ton)",
            hovermode='x unified',
            template='plotly_white',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)

    # ---- Grafik 2: Persentase Pengelolaan ----
    with col2:
        st.markdown("### 🎯 Persentase Pengelolaan Sampah")
        yearly_pct = df_strict.groupby('Tahun').agg({
            'pct_B': 'mean',
            'pct_C': 'mean',
            'pct_Managed': 'mean'
        }).reset_index()

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=yearly_pct['Tahun'], y=yearly_pct['pct_B'],
            name='% Pengurangan', mode='lines+markers', line=dict(width=3)
        ))
        fig.add_trace(go.Scatter(
            x=yearly_pct['Tahun'], y=yearly_pct['pct_C'],
            name='% Penanganan', mode='lines+markers', line=dict(width=3)
        ))
        fig.add_trace(go.Scatter(
            x=yearly_pct['Tahun'], y=yearly_pct['pct_Managed'],
            name='% Terkelola', mode='lines+markers', line=dict(width=3)
        ))
        fig.update_layout(
            title="Rata-rata Persentase Pengelolaan",
            xaxis_title="Tahun",
            yaxis_title="Persentase (%)",
            hovermode='x unified',
            template='plotly_white',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)

    # ======== Bagian 2: Top 15 Provinsi ========
    st.markdown("### 🏆 Top 15 Provinsi dengan Timbulan Sampah Tertinggi")

    # Hitung total per provinsi dan ambil 15 terbesar
    top_provinsi = (
        latest_data.groupby('Provinsi')['A']
        .sum()
        .sort_values(ascending=False)
        .head(15)
    )

    top_provinsi = top_provinsi.iloc[::-1]

    # Plot horizontal bar chart
    fig = px.bar(
        y=top_provinsi.index,
        x=top_provinsi.values,
        orientation='h',
        labels={'x': 'Total Timbulan (ton)', 'y': 'Provinsi'},
        color=top_provinsi.values,
        color_continuous_scale='Blues'
    )
    fig.update_layout(
        height=500,
        xaxis_title="Total Timbulan (ton)",
        yaxis_title="Provinsi",
        title="15 Provinsi dengan Timbulan Sampah Tertinggi",
        showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)

# ==================== MENU 2: ANALISIS PER PROVINSI ====================
elif menu == "📈 Analisis Per Provinsi":
    st.markdown('<div class="sub-header">🗺️ Analisis Detail Per Provinsi</div>', unsafe_allow_html=True)

    # Pilih provinsi
    provinsi_list = sorted(df_strict['Provinsi'].unique().tolist())
    selected_provinsi = st.selectbox("🔍 Pilih Provinsi:", provinsi_list)

    prov_data = df_strict[df_strict['Provinsi'] == selected_provinsi].copy()

    if len(prov_data) > 0:
        # Tab untuk data aktual dan prediksi
        tab1, tab2, tab3 = st.tabs(["📊 Data Aktual", "🔮 Prediksi 2025", "📉 Trend & Analisis"])

        with tab1:
            st.markdown(f"### Data Aktual - {selected_provinsi}")

            # Filter tahun
            year_options = sorted(prov_data['Tahun'].dropna().unique().tolist())
            selected_year = st.selectbox("Pilih Tahun:", year_options,
                                        index=len(year_options)-1 if year_options else 0)

            year_data = prov_data[prov_data['Tahun'] == selected_year]

            if len(year_data) > 0:
                # Metrics per kabupaten/kota
                st.markdown("#### 📍 Data per Kabupaten/Kota")

                display_df = year_data[['Kabupaten/Kota', 'A', 'B', 'C', 'Managed',
                                        'RecycleRate', 'pct_Managed']].copy()
                display_df.columns = ['Kabupaten/Kota', 'Timbulan (ton)',
                                     'Pengurangan (ton)', 'Penanganan (ton)',
                                     'Terkelola (ton)', 'Recycle Rate (%)', '% Terkelola']

                st.dataframe(
                    display_df.style.format({
                        'Timbulan (ton)': '{:,.0f}',
                        'Pengurangan (ton)': '{:,.0f}',
                        'Penanganan (ton)': '{:,.0f}',
                        'Terkelola (ton)': '{:,.0f}',
                        'Recycle Rate (%)': '{:.2f}',
                        '% Terkelola': '{:.2f}'
                    }).background_gradient(subset=['Timbulan (ton)'], cmap='Blues'),
                    use_container_width=True,
                    height=400
                )

                # Visualisasi
                col1, col2 = st.columns(2)

                with col1:
                    fig = px.bar(
                        year_data.sort_values('A', ascending=True).tail(10),
                        x='A',
                        y='Kabupaten/Kota',
                        orientation='h',
                        title='Top 10 Kabupaten/Kota - Timbulan Tertinggi',
                        labels={'A': 'Timbulan (ton)', 'Kabupaten/Kota': ''},
                        color='A',
                        color_continuous_scale='Reds'
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with col2:
                    fig = px.scatter(
                        year_data,
                        x='A',
                        y='Managed',
                        size='RecycleRate',
                        hover_data=['Kabupaten/Kota'],
                        title='Hubungan Timbulan vs Terkelola',
                        labels={'A': 'Timbulan (ton)', 'Managed': 'Terkelola (ton)'},
                        color='pct_Managed',
                        color_continuous_scale='Viridis'
                    )
                    fig.add_trace(go.Scatter(
                        x=[0, year_data['A'].max()],
                        y=[0, year_data['A'].max()],
                        mode='lines',
                        name='y=x',
                        line=dict(dash='dash', color='red')
                    ))
                    st.plotly_chart(fig, use_container_width=True)

        with tab2:
            st.markdown(f"### 🔮 Prediksi Timbulan Sampah 2025 - {selected_provinsi}")

            # Gunakan seluruh data historis provinsi
            train_data = prov_data.copy()
            train_data = train_data.sort_values('Tahun')

            # Pastikan datanya cukup panjang
            if len(train_data['Tahun'].unique()) >= 2:
                # Hitung total timbulan per tahun
                yearly_data = train_data.groupby('Tahun')['A'].sum().reset_index()

                # --- Model Linear Regression (tanpa log transform) ---
                from sklearn.linear_model import LinearRegression
                X = yearly_data[['Tahun']]
                y = yearly_data['A']

                model_trend = LinearRegression()
                model_trend.fit(X, y)

                # Prediksi tahun 2025
                pred_2025 = model_trend.predict([[2025]])[0]

                # Data aktual terakhir
                last_year = yearly_data['Tahun'].max()
                actual_last = yearly_data.loc[yearly_data['Tahun'] == last_year, 'A'].values[0]
                change_pct = ((pred_2025 - actual_last) / actual_last * 100)

                # --- Tampilkan hasil utama ---
                st.success(f"📈 Prediksi total timbulan sampah 2025 di {selected_provinsi}: **{pred_2025:,.0f} ton**")
                st.metric("Perubahan dari Tahun Terakhir", f"{change_pct:+.2f}%")

                # --- Visualisasi tanpa garis tren ---
                fig = go.Figure()

                # Plot data aktual
                fig.add_trace(go.Scatter(
                    x=yearly_data['Tahun'],
                    y=yearly_data['A'],
                    mode='lines+markers',
                    name='Aktual',
                    line=dict(width=3)
                ))

                # Titik bintang untuk prediksi 2025
                fig.add_trace(go.Scatter(
                    x=[2025],
                    y=[pred_2025],
                    mode='markers+text',
                    name='Prediksi 2025',
                    text=['Prediksi 2025'],
                    textposition='top center',
                    marker=dict(size=14, color='red', symbol='star')
                ))

                fig.update_layout(
                    title=f"📊 Trend Timbulan Sampah & Prediksi 2025 - {selected_provinsi}",
                    xaxis_title="Tahun",
                    yaxis_title="Timbulan (ton)",
                    hovermode="x unified",
                    height=500
                )

                st.plotly_chart(fig, use_container_width=True)

            else:
                st.warning("Data historis tidak cukup untuk memproyeksikan tahun 2025.")


        with tab3:
            st.markdown(f"### 📉 Trend & Analisis - {selected_provinsi}")

            # Trend timbulan per tahun
            yearly_prov = prov_data.groupby('Tahun').agg({
                'A': 'sum',
                'B': 'sum',
                'C': 'sum',
                'Managed': 'sum',
                'RecycleRate': 'mean'
            }).reset_index()

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=yearly_prov['Tahun'],
                y=yearly_prov['A'],
                mode='lines+markers',
                name='Timbulan',
                line=dict(color='#1f77b4', width=3)
            ))

            fig.add_trace(go.Scatter(
                x=yearly_prov['Tahun'],
                y=yearly_prov['Managed'],
                mode='lines+markers',
                name='Terkelola',
                line=dict(color='#2ca02c', width=3)
            ))

            fig.update_layout(
                title=f'Trend Timbulan dan Pengelolaan Sampah - {selected_provinsi}',
                xaxis_title='Tahun',
                yaxis_title='Jumlah (ton)',
                hovermode='x unified',
                height=500
            )

            st.plotly_chart(fig, use_container_width=True)

            # Analisis Recycle Rate
            fig2 = px.line(
                yearly_prov,
                x='Tahun',
                y='RecycleRate',
                markers=True,
                title=f'Trend Recycle Rate - {selected_provinsi}',
                labels={'RecycleRate': 'Recycle Rate (%)'}
            )
            fig2.update_traces(line=dict(width=3))
            fig2.update_layout(height=400)

            st.plotly_chart(fig2, use_container_width=True)
    else:
        st.warning(f"Data tidak tersedia untuk provinsi {selected_provinsi}")

# ==================== MENU 3: PREDIKSI CUSTOM ====================
elif menu == "🔮 Prediksi Custom":
    st.markdown('<div class="sub-header">🎯 Prediksi Custom dengan Input Manual</div>', unsafe_allow_html=True)

    # Tambahkan style global biar info-box mirip menu perbandingan model
    st.markdown("""
        <style>
        .info-box {
            background-color: rgba(240, 240, 240, 0.1);
            color: #ffffff;
            padding: 14px 18px;
            border-radius: 8px;
            border-left: 5px solid #00C853;
            margin-bottom: 15px;
            font-size: 15px;
        }
        </style>
    """, unsafe_allow_html=True)

    # 📝 Kotak informasi cara penggunaan
    st.markdown("""
    <div class="info-box">
    📝 <b>Cara Penggunaan:</b><br>
    Masukkan nilai untuk setiap parameter di bawah ini, kemudian klik tombol
    <b>"Prediksi Timbulan Sampah 2025"</b> untuk melihat hasil prediksi.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # ========== Input Data ==========
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 📊 Input Data Timbulan & Pengelolaan")

        A_input = st.number_input(
            "Timbulan Sampah (A) [ton/tahun]:",
            min_value=0.0,
            value=50000.0,
            step=1000.0,
            help="Total timbulan sampah tahunan dalam ton"
        )

        B_input = st.number_input(
            "Pengurangan Sampah (B) [ton/tahun]:",
            min_value=0.0,
            value=5000.0,
            step=100.0,
            help="Total pengurangan sampah tahunan dalam ton"
        )

        C_input = st.number_input(
            "Penanganan Sampah (C) [ton/tahun]:",
            min_value=0.0,
            value=10000.0,
            step=100.0,
            help="Total penanganan sampah tahunan dalam ton"
        )

        Managed_input = st.number_input(
            "Sampah Terkelola (Managed) [ton/tahun]:",
            min_value=0.0,
            value=15000.0,
            step=100.0,
            help="Total sampah terkelola (B+C)"
        )

    with col2:
        st.markdown("#### ♻️ Input Recycle Rate & Persentase Otomatis")

        RecycleRate_input = st.number_input(
            "Recycle Rate [%]:",
            min_value=0.0,
            max_value=100.0,
            value=10.0,
            step=0.1,
            help="Persentase daur ulang sampah"
        )

        # Hitung persentase otomatis
        pct_B = (B_input / A_input * 100) if A_input > 0 else 0
        pct_C = (C_input / A_input * 100) if A_input > 0 else 0
        pct_Managed = (Managed_input / A_input * 100) if A_input > 0 else 0

        st.metric("Persentase Pengurangan (pct_B)", f"{pct_B:.2f}%")
        st.metric("Persentase Penanganan (pct_C)", f"{pct_C:.2f}%")
        st.metric("Persentase Terkelola (pct_Managed)", f"{pct_Managed:.2f}%")

    st.markdown("---")

    # ========== Prediksi ==========
    if st.button("🔮 Prediksi Timbulan Sampah 2025", type="primary", use_container_width=True):
        # Siapkan input untuk model
        A_log_input = np.log1p(A_input)

        custom_input = pd.DataFrame({
            'A_log': [A_log_input],
            'B': [B_input],
            'C': [C_input],
            'Managed': [Managed_input],
            'RecycleRate': [RecycleRate_input],
            'pct_B': [pct_B],
            'pct_C': [pct_C],
            'pct_Managed': [pct_Managed]
        })

        # Prediksi
        pred_log = model.predict(custom_input[features])
        pred_2025 = np.expm1(pred_log)[0]

        # Tampilkan hasil
        st.markdown("### 🎉 Hasil Prediksi")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.markdown("**Input Timbulan (2024)**")
            st.markdown(f"<h2>{A_input:,.0f} ton</h2>", unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.markdown("**Prediksi Timbulan (2025)**")
            st.markdown(f"<h2>{pred_2025:,.0f} ton</h2>", unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with col3:
            change = pred_2025 - A_input
            change_pct = (change / A_input * 100) if A_input > 0 else 0
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.markdown("**Perubahan**")
            st.markdown(f"<h2>{change_pct:+.2f}%</h2>", unsafe_allow_html=True)
            st.markdown(f"<p>{change:+,.0f} ton</p>", unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # Visualisasi
        st.markdown("### 📊 Visualisasi Prediksi")

        fig = go.Figure()
        categories = ['Timbulan 2024', 'Prediksi 2025']
        values = [A_input, pred_2025]
        colors = ['#66b3ff', '#004c99']

        fig.add_trace(go.Bar(
            x=categories,
            y=values,
            text=[f'{v:,.0f} ton' for v in values],
            textposition='outside',
            marker=dict(color=colors),
            showlegend=False
        ))

        fig.update_layout(
            title='Perbandingan Timbulan Sampah',
            yaxis_title='Jumlah (ton)',
            height=400,
            template='plotly_white'
        )
        st.plotly_chart(fig, use_container_width=True)

        # Info tambahan
        st.markdown("### 📋 Ringkasan Input")

        summary_df = pd.DataFrame({
            'Parameter': ['Timbulan (A)', 'Pengurangan (B)', 'Penanganan (C)',
                         'Terkelola', 'Recycle Rate', '% Pengurangan',
                         '% Penanganan', '% Terkelola'],
            'Nilai': [f'{A_input:,.0f} ton', f'{B_input:,.0f} ton',
                     f'{C_input:,.0f} ton', f'{Managed_input:,.0f} ton',
                     f'{RecycleRate_input:.2f}%', f'{pct_B:.2f}%', f'{pct_C:.2f}%', f'{pct_Managed:.2f}%']
        })

        st.dataframe(summary_df, use_container_width=True, hide_index=True)

# ==================== MENU 4: PERBANDINGAN MODEL ====================
elif menu == "📊 Perbandingan Model":
    st.markdown('<div class="sub-header">🔬 Perbandingan Performa Model</div>', unsafe_allow_html=True)

    # Styling global biar info-box & tabel kebaca di dark mode
    st.markdown("""
        <style>
        /* Info Box */
        .info-box {
            background-color: rgba(240, 240, 240, 0.1);
            color: #ffffff;
            padding: 14px 18px;
            border-radius: 8px;
            border-left: 5px solid #00C853;
            margin-bottom: 15px;
            font-size: 15px;
        }
        /* Dataframe text visibility */
        [data-testid="stDataFrame"] table {
            color: #ffffff !important;
            font-size: 15px !important;
        }
        /* Metric Titles */
        .metric-title {
            color: #ffffff !important;
        }
        </style>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
    📊 <b>Informasi:</b><br>
    Halaman ini menampilkan perbandingan performa antara tiga algoritma machine learning:<br>
    <b>Linear Regression</b>, <b>Random Forest</b>, dan <b>Gradient Boosting</b>,
    baik pada data original maupun setelah transformasi logaritmik.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Tab untuk original dan log-transformed
    tab1, tab2, tab3 = st.tabs(["📊 Data Original", "🔄 Data Log-Transformed", "📈 Perbandingan"])

    # ==================== TAB 1: DATA ORIGINAL ====================
    with tab1:
        st.markdown("### 📘 Evaluasi Model - Data Original")

        # Tabel Evaluasi
        st.dataframe(
            df_eval.style.highlight_max(subset=['R²'], color='#00E676')
                         .highlight_min(subset=['MAE', 'RMSE'], color='#00E676')
                         .format({'R²': '{:.4f}', 'MAE': '{:,.2f}', 'RMSE': '{:,.2f}'}),
            use_container_width=True
        )

        # Visualisasi
        col1, col2 = st.columns(2)

        with col1:
            fig = px.bar(
                df_eval,
                x='Model',
                y='R²',
                title='R² Score - Data Original',
                color='R²',
                color_continuous_scale='Blues',
                text_auto='.4f'
            )
            fig.update_traces(textposition='inside')
            fig.update_layout(showlegend=False, height=420, margin=dict(t=80, b=40))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = go.Figure()
            fig.add_trace(go.Bar(x=df_eval['Model'], y=df_eval['MAE'], name='MAE'))
            fig.add_trace(go.Bar(x=df_eval['Model'], y=df_eval['RMSE'], name='RMSE'))
            fig.update_layout(
                title='MAE & RMSE - Data Original',
                yaxis_title='Error Value',
                barmode='group',
                height=420,
                margin=dict(t=80, b=40)
            )
            st.plotly_chart(fig, use_container_width=True)

    # ==================== TAB 2: LOG-TRANSFORMED ====================
    with tab2:
        st.markdown("### 📗 Evaluasi Model - Data Log-Transformed")

        st.dataframe(
            df_eval_log.style.highlight_max(subset=['R²'], color='#00E676')
                             .highlight_min(subset=['MAE', 'RMSE'], color='#00E676')
                             .format({'R²': '{:.4f}', 'MAE': '{:,.2f}', 'RMSE': '{:,.2f}'}),
            use_container_width=True
        )

        col1, col2 = st.columns(2)

        with col1:
            fig = px.bar(
                df_eval_log,
                x='Model',
                y='R²',
                title='R² Score - Log Transformed',
                color='R²',
                color_continuous_scale='Greens',
                text_auto='.4f'
            )
            fig.update_traces(textposition='inside')
            fig.update_layout(showlegend=False, height=420, margin=dict(t=80, b=40))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = go.Figure()
            fig.add_trace(go.Bar(x=df_eval_log['Model'], y=df_eval_log['MAE'], name='MAE'))
            fig.add_trace(go.Bar(x=df_eval_log['Model'], y=df_eval_log['RMSE'], name='RMSE'))
            fig.update_layout(
                title='MAE & RMSE - Log Transformed',
                yaxis_title='Error Value',
                barmode='group',
                height=420,
                margin=dict(t=80, b=40)
            )
            st.plotly_chart(fig, use_container_width=True)

    # ==================== TAB 3: PERBANDINGAN ====================
    with tab3:
        st.markdown("### 📊 Perbandingan Keseluruhan")

        # Gabungkan data
        df_comparison = pd.concat([
            df_eval.assign(DataType='Original'),
            df_eval_log.assign(DataType='Log Transformed')
        ])

        # Grafik R²
        fig = px.bar(
            df_comparison,
            x='Model',
            y='R²',
            color='DataType',
            barmode='group',
            title='Perbandingan R² Score',
            text_auto='.4f',
            color_discrete_sequence=['#29B6F6', '#66BB6A']
        )
        fig.update_traces(textposition='inside')
        fig.update_layout(height=480, margin=dict(t=80, b=40))
        st.plotly_chart(fig, use_container_width=True)

        # MAE & RMSE Comparison
        col1, col2 = st.columns(2)

        with col1:
            fig = px.bar(
                df_comparison,
                x='Model',
                y='MAE',
                color='DataType',
                barmode='group',
                title='Perbandingan MAE',
                text_auto='.2f',
                color_discrete_sequence=['#29B6F6', '#66BB6A']
            )
            fig.update_layout(height=420, margin=dict(t=80, b=40))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = px.bar(
                df_comparison,
                x='Model',
                y='RMSE',
                color='DataType',
                barmode='group',
                title='Perbandingan RMSE',
                text_auto='.2f',
                color_discrete_sequence=['#29B6F6', '#66BB6A']
            )
            fig.update_layout(height=420, margin=dict(t=80, b=40))
            st.plotly_chart(fig, use_container_width=True)

        # ==================== BEST MODEL ====================
        st.markdown("### 🏆 Model Terbaik")

        best_original = df_eval.sort_values('R²', ascending=False).iloc[0]
        best_log = df_eval_log.sort_values('R²', ascending=False).iloc[0]

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### 📘 Data Original")
            st.success(f"""
            **Model:** {best_original['Model']}
            • **R²:** {best_original['R²']:.4f}
            • **MAE:** {best_original['MAE']:,.2f}
            • **RMSE:** {best_original['RMSE']:,.2f}
            """)

        with col2:
            st.markdown("#### 📗 Data Log-Transformed")
            st.success(f"""
            **Model:** {best_log['Model']}
            • **R²:** {best_log['R²']:.4f}
            • **MAE:** {best_log['MAE']:,.2f}
            • **RMSE:** {best_log['RMSE']:,.2f}
            """)

# ==================== MENU 5: TREND ANALYSIS ====================
elif menu == "📉 Trend Analysis":
    st.markdown('<div class="sub-header">📈 Analisis Trend Nasional</div>', unsafe_allow_html=True)

    # Filter data berdasarkan tahun yang dipilih
    if selected_years:
        filtered_data = df_strict[df_strict['Tahun'].isin(selected_years)]
    else:
        filtered_data = df_strict

    # Aggregate nasional
    national_trend = filtered_data.groupby('Tahun').agg({
        'A': 'sum',
        'B': 'sum',
        'C': 'sum',
        'Managed': 'sum',
        'D': 'sum',
        'E': 'sum',
        'RecycleRate': 'mean',
        'pct_B': 'mean',
        'pct_C': 'mean',
        'pct_Managed': 'mean'
    }).reset_index()

    # Time series plot - Timbulan Nasional
    st.markdown("### 📊 Trend Timbulan Sampah Nasional")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=national_trend['Tahun'],
        y=national_trend['A'],
        mode='lines+markers',
        name='Total Timbulan',
        line=dict(color='#1f77b4', width=4),
        marker=dict(size=12),
        fill='tozeroy',
        fillcolor='rgba(31, 119, 180, 0.2)'
    ))

    # Tambahkan trendline
    from scipy import stats
    if len(national_trend) > 1:
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            national_trend['Tahun'], national_trend['A']
        )
        trendline = slope * national_trend['Tahun'] + intercept

        fig.add_trace(go.Scatter(
            x=national_trend['Tahun'],
            y=trendline,
            mode='lines',
            name=f'Trendline (R²={r_value**2:.3f})',
            line=dict(color='red', dash='dash', width=2)
        ))

    fig.update_layout(
        title='Total Timbulan Sampah Nasional per Tahun',
        xaxis_title='Tahun',
        yaxis_title='Total Timbulan (ton)',
        hovermode='x unified',
        height=500
    )

    st.plotly_chart(fig, use_container_width=True)

    # Breakdown komponen
    st.markdown("### 🔍 Breakdown Komponen Pengelolaan")

    col1, col2 = st.columns(2)

    with col1:
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=national_trend['Tahun'],
            y=national_trend['B'],
            mode='lines+markers',
            name='Pengurangan (B)',
            line=dict(width=3)
        ))

        fig.add_trace(go.Scatter(
            x=national_trend['Tahun'],
            y=national_trend['C'],
            mode='lines+markers',
            name='Penanganan (C)',
            line=dict(width=3)
        ))

        fig.add_trace(go.Scatter(
            x=national_trend['Tahun'],
            y=national_trend['Managed'],
            mode='lines+markers',
            name='Terkelola (B+C)',
            line=dict(width=3, dash='dash')
        ))

        fig.update_layout(
            title='Trend Komponen Pengelolaan Sampah',
            xaxis_title='Tahun',
            yaxis_title='Jumlah (ton)',
            hovermode='x unified',
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=national_trend['Tahun'],
            y=national_trend['pct_B'],
            mode='lines+markers',
            name='% Pengurangan',
            line=dict(width=3)
        ))

        fig.add_trace(go.Scatter(
            x=national_trend['Tahun'],
            y=national_trend['pct_C'],
            mode='lines+markers',
            name='% Penanganan',
            line=dict(width=3)
        ))

        fig.add_trace(go.Scatter(
            x=national_trend['Tahun'],
            y=national_trend['pct_Managed'],
            mode='lines+markers',
            name='% Terkelola',
            line=dict(width=3, dash='dash')
        ))

        fig.update_layout(
            title='Trend Persentase Pengelolaan',
            xaxis_title='Tahun',
            yaxis_title='Persentase (%)',
            hovermode='x unified',
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

    # Recycle Rate Analysis
    st.markdown("### ♻️ Analisis Recycle Rate")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=national_trend['Tahun'],
        y=national_trend['RecycleRate'],
        mode='lines+markers',
        name='Recycle Rate',
        line=dict(color='green', width=4),
        marker=dict(size=12),
        fill='tozeroy',
        fillcolor='rgba(0, 128, 0, 0.2)'
    ))

    fig.update_layout(
        title='Trend Recycle Rate Nasional',
        xaxis_title='Tahun',
        yaxis_title='Recycle Rate (%)',
        hovermode='x unified',
        height=400
    )

    st.plotly_chart(fig, use_container_width=True)

    # Year-over-Year Growth Rate
    st.markdown("### 📈 Pertumbuhan Year-over-Year")

    if len(national_trend) > 1:
        growth_data = national_trend.copy()
        growth_data['Growth_A'] = growth_data['A'].pct_change() * 100
        growth_data['Growth_Managed'] = growth_data['Managed'].pct_change() * 100

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=growth_data['Tahun'],
            y=growth_data['Growth_A'],
            name='Growth Timbulan',
            marker_color='lightcoral'
        ))

        fig.add_trace(go.Bar(
            x=growth_data['Tahun'],
            y=growth_data['Growth_Managed'],
            name='Growth Terkelola',
            marker_color='lightgreen'
        ))

        fig.update_layout(
            title='Pertumbuhan Tahunan (%)',
            xaxis_title='Tahun',
            yaxis_title='Pertumbuhan (%)',
            barmode='group',
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

    # Correlation Matrix
    st.markdown("### 🔗 Matriks Korelasi")

    corr_cols = ['A', 'B', 'C', 'Managed', 'RecycleRate', 'pct_B', 'pct_C', 'pct_Managed']
    corr_data = filtered_data[corr_cols].corr()

    fig = px.imshow(
        corr_data,
        text_auto='.2f',
        color_continuous_scale='RdBu_r',
        aspect='auto',
        title='Korelasi Antar Variabel'
    )
    fig.update_layout(height=600)

    st.plotly_chart(fig, use_container_width=True)

# ==================== MENU 6: ABOUT ====================
elif menu == "ℹ️ About":
    st.markdown('<div class="sub-header">ℹ️ Tentang Sistem</div>', unsafe_allow_html=True)

    st.markdown("""
    ## 🌟 Sistem Prediksi Timbulan Sampah Nasional

    ### 📋 Deskripsi Proyek
    Aplikasi web interaktif ini dikembangkan untuk memprediksi timbulan sampah nasional
    berdasarkan data SIPSN (Sistem Informasi Pengelolaan Sampah Nasional) dari Kementerian
    Lingkungan Hidup dan Kehutanan (KLHK).

    ### 🎯 Tujuan
    - Memberikan prediksi akurat untuk timbulan sampah tahun mendatang
    - Membantu perencanaan dan kebijakan pengelolaan sampah
    - Menyediakan visualisasi interaktif untuk analisis data
    - Mendukung pengambilan keputusan berbasis data

    ### 🤖 Algoritma Machine Learning
    Sistem ini menggunakan tiga algoritma utama:

    1. **Linear Regression** ⭐ (Model Terbaik)
       - R² Score: 0.9965
       - MAE: 4,834.38
       - RMSE: 11,373.09

    2. **Random Forest Regressor**
       - Ensemble learning dengan 400 decision trees
       - Mampu menangkap pola non-linear

    3. **Gradient Boosting Regressor**
       - Sequential ensemble method
       - Optimasi bertahap untuk meningkatkan akurasi

    ### 📊 Fitur Dataset
    - **A**: Timbulan Sampah Tahunan (ton/tahun)
    - **B**: Pengurangan Sampah Tahunan (ton/tahun)
    - **C**: Penanganan Sampah Tahunan (ton/tahun)
    - **Managed**: Sampah Terkelola (B+C)
    - **RecycleRate**: Tingkat Daur Ulang (%)
    - **pct_B, pct_C, pct_Managed**: Persentase masing-masing komponen

    ### 🔬 Metodologi
    1. **Data Preprocessing**
       - Pembersihan data dan handling missing values
       - Feature engineering (persentase, ratio)
       - Outlier detection dengan Z-score
       - Log transformation untuk stabilisasi varians

    2. **Model Training**
       - Train-Validation-Test split berdasarkan tahun
       - Hyperparameter tuning
       - Cross-validation

    3. **Evaluation**
       - R² Score (Coefficient of Determination)
       - MAE (Mean Absolute Error)
       - RMSE (Root Mean Squared Error)

    ### 👥 Tim Pengembang
    **Kelompok 3:**
    - Aida Azzahra (1519622008)
    - Azril Yanuar Hakim (1519622011)
    - Raynaldi Pratama Febriansyah (1519622010)

    ### 🛠️ Technology Stack
    - **Frontend**: Streamlit
    - **Data Processing**: Pandas, NumPy
    - **Machine Learning**: Scikit-learn
    - **Visualization**: Plotly, Matplotlib, Seaborn
    - **Deployment**: Ngrok (Public URL)

    ### 📞 Kontak & Dukungan
    Untuk pertanyaan, saran, atau dukungan teknis, silakan hubungi tim pengembang.

    ### 📄 Lisensi
    © 2025 - Sistem Prediksi Timbulan Sampah Nasional. All rights reserved.

    ---

    """)

    # Statistics
    st.markdown("### 📊 Statistik Sistem")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Data Points", f"{len(df_strict):,}")

    with col2:
        st.metric("Jumlah Provinsi", f"{df_strict['Provinsi'].nunique()}")

    with col3:
        st.metric("Jumlah Kab/Kota", f"{df_strict['Kabupaten/Kota'].nunique()}")

    with col4:
        st.metric("Rentang Tahun", f"{df_strict['Tahun'].min()}-{df_strict['Tahun'].max()}")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>♻️ Sistem Prediksi Timbulan Sampah Nasional | © 2025 Kelompok 3</p>
    <p>Powered by Streamlit • Scikit-learn • Plotly</p>
</div>
""", unsafe_allow_html=True)
