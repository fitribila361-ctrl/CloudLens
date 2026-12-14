# Klasifikasi Awan & Edukasi Cuaca

Aplikasi berbasis Streamlit dan `MobileNetV2` untuk mengklasifikasikan foto awan menjadi 4 kategori utama (**Cumulus**, **Cirrus**, **Stratus**, dan **Nimbus**) beserta gambaran cuaca dan saran aktivitas.

## Menu Aplikasi
- **Beranda:** Pengenalan aplikasi, metrik ringkas, dan rangkuman 4 kelompok awan.
- **Fitur:** Unggah foto awan, tampilkan prediksi, tingkat keyakinan, gambaran cuaca, saran, grafik probabilitas 4 kelas, dan riwayat uji coba sesi.
- **Edukasi:** Penjelasan ciri visual, potensi cuaca, saran praktis, serta latihan singkat tebak tanda langit.
- **Tentang:** Ringkasan arsitektur model, dataset CCSN, dan batasan penggunaan.

## Cara Menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py
