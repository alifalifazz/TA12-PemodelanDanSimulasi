import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

# ===============================
# KONFIGURASI HALAMAN
# ===============================
st.set_page_config(
    page_title="EDA Time Series – Air Passengers",
    layout="wide"
)

st.title("📊 Jurnal Eksplorasi Data Time Series")
st.subheader("Dataset: Air Passengers")

st.markdown("""
Dalam mata kuliah **Pemodelan dan Simulasi**, eksplorasi data time series dilakukan untuk
memahami perilaku sistem sebelum membangun model simulasi.
Aplikasi web ini menyajikan hasil **EDA Journal** secara interaktif.
""")

# ===============================
# LOAD DATA
# ===============================
df = pd.read_csv("dataset/AirPassengers.csv")
df['Month'] = pd.to_datetime(df['Month'])
df.set_index('Month', inplace=True)

# ===============================
# JURNAL PART 1
# ===============================
st.header("🔹 Jurnal Part 1: The First Encounter (Setup & Cleaning)")
st.markdown("""
Pada tahap awal, dataset dimuat dan kolom waktu dikonversi ke format datetime
serta dijadikan sebagai index. Hasil pengecekan menunjukkan bahwa tidak terdapat
missing value sehingga data siap dianalisis.
""")

st.write("📌 Contoh Data:")
st.dataframe(df.head())

# ===============================
# JURNAL PART 2
# ===============================
st.header("🔹 Jurnal Part 2: Visual Inspection")

fig1, ax1 = plt.subplots(figsize=(10,4))
ax1.plot(df.index, df['#Passengers'])
ax1.set_title("Jumlah Penumpang Pesawat per Bulan")
ax1.set_xlabel("Tahun")
ax1.set_ylabel("Jumlah Penumpang")
ax1.grid()
st.pyplot(fig1)

monthly_avg = df['#Passengers'].resample('M').mean()

fig2, ax2 = plt.subplots(figsize=(10,4))
ax2.plot(monthly_avg.index, monthly_avg.values)
ax2.set_title("Rata-rata Bulanan Penumpang Pesawat")
ax2.set_xlabel("Tahun")
ax2.set_ylabel("Jumlah Penumpang")
ax2.grid()
st.pyplot(fig2)

st.markdown("""
Visualisasi menunjukkan adanya **tren kenaikan** jumlah penumpang dari tahun ke tahun
serta **pola musiman tahunan**, di mana jumlah penumpang cenderung meningkat
pada pertengahan hingga akhir tahun.
""")

# ===============================
# JURNAL PART 3
# ===============================
st.header("🔹 Jurnal Part 3: Decomposing the Pattern")

decomposition = seasonal_decompose(
    df['#Passengers'],
    model='multiplicative',
    period=12
)

fig3 = decomposition.plot()
fig3.set_size_inches(10,8)
st.pyplot(fig3)

st.markdown("""
Hasil dekomposisi menunjukkan bahwa data memiliki tren meningkat,
pola musiman tahunan yang kuat, serta komponen residual yang bersifat acak.
""")

# ===============================
# JURNAL PART 4
# ===============================
st.header("🔹 Jurnal Part 4: Statistical Health Check")

rolling_mean = df['#Passengers'].rolling(window=12).mean()
rolling_std = df['#Passengers'].rolling(window=12).std()

fig4, ax4 = plt.subplots(figsize=(10,4))
ax4.plot(df['#Passengers'], label="Data Asli")
ax4.plot(rolling_mean, label="Rolling Mean")
ax4.plot(rolling_std, label="Rolling Std")
ax4.legend()
ax4.grid()
st.pyplot(fig4)

st.markdown("""
Rolling mean dan rolling standard deviation berubah sepanjang waktu,
yang mengonfirmasi bahwa data **tidak stasioner**.
""")

# ===============================
# FOOTER
# ===============================
st.markdown("---")
st.markdown("📘 **Pemodelan dan Simulasi – EDA Time Series**")
