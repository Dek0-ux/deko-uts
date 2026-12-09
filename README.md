# Retail Intelligence — Integrasi Data Mining & Business Intelligence

Platform analitik ritel berbasis **Python + Streamlit**. Alur aplikasinya nyata:
unggah data → profiling/preprocessing/audit → Apriori dan RFM/K-Means → BI,
rekomendasi, serta ekspor Excel/PDF.

## Struktur proyek

```text
.
├── streamlit_app.py                 # Entry point, cover, login gate, navigasi
├── app.py                            # Compatibility launcher dan exports
├── modules/
│   ├── authentication.py             # Secrets, PBKDF2, verifikasi login
│   ├── cache.py                      # Cache data berscope sesi dengan TTL
│   ├── common.py                     # Workspace, upload, kolom, format
│   ├── profiling.py                  # Profil kolom dan pencilan
│   ├── preprocessing.py              # Cleaning dan imputasi opsional
│   ├── validation.py                 # Audit aturan bisnis dan kesiapan Apriori
│   ├── apriori.py                    # Apriori mlxtend dan fallback Pandas
│   ├── kmeans.py                     # Fitur RFM, scaling, clustering
│   ├── dashboard.py                  # Orkestrasi analisis dan KPI
│   ├── recommendations.py            # Insight berdasarkan hasil aktual
│   ├── visualizations.py              # Grafik interaktif Plotly
│   ├── export.py                     # Workbook Excel dan laporan PDF
│   └── ui.py                         # Renderer halaman Streamlit
├── assets/css/premium.css             # Tema dark enterprise
├── .streamlit/config.toml             # Tema dan batas upload
├── .streamlit/secrets.toml.example    # Contoh konfigurasi login, tanpa secret nyata
├── static/img/deko.jpg                # Foto profil pengembang
├── tests/                             # Tes analitik, UI, dan deployment
├── requirements.txt
└── render.yaml
```

## Instalasi dan menjalankan di Windows

Jalankan di PowerShell dari folder proyek:

```powershell
cd C:\xampp\htdocs\UTS
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Jalankan langsung dengan akun demo publik:

```powershell
python -m streamlit run streamlit_app.py
```

Login demo: **username `demo`**, **password `retail2026`**. Keduanya ditampilkan
pada halaman login dan otomatis diisi. Akun ini sengaja bersifat publik untuk
demonstrasi; jangan unggah data sensitif atau memakai kredensial ini untuk
melindungi informasi privat.

Untuk mengganti akun demo dengan kredensial privat, salin template:

```powershell
Copy-Item .streamlit\secrets.toml.example .streamlit\secrets.toml
```

Buat hash password PBKDF2-SHA256. Perintah ini meminta password tanpa menampilkannya:

```powershell
python -c "import getpass,hashlib,secrets; p=getpass.getpass('Password: '); s=secrets.token_hex(16); h=hashlib.pbkdf2_hmac('sha256',p.encode(),bytes.fromhex(s),600000).hex(); print('salt = ' + s); print('hash = ' + h)"
```

Isi konfigurasi `.streamlit\secrets.toml` menggunakan hasil perintah:

```toml
[auth]
username = "nama-pengguna"
password_salt = "salt-hex-dari-perintah"
password_hash = "hash-hex-dari-perintah"
```

File `secrets.toml` diabaikan Git. Jangan pernah mengunggah password, salt, atau hash
ke repository. Kredensial pada `[auth]` atau environment variables akan menggantikan
akun demo publik.

Buka alamat yang ditampilkan Streamlit, biasanya `http://localhost:8501`. Untuk
menghentikan aplikasi tekan **Ctrl+C**. `python -m streamlit run app.py` juga tersedia
sebagai launcher kompatibilitas.

Pada halaman **Dataset Management**, pilih workbook P8 yang sudah tersedia (sheet
`Data_Raw` dipilih secara bawaan) atau pilih **Upload dataset baru** untuk memuat
file CSV/Excel lain.

Kredensial privat juga dapat diatur melalui `APP_USERNAME`, `APP_PASSWORD_SALT`, dan
`APP_PASSWORD_HASH`. Konfigurasi yang tidak lengkap atau hash tidak valid akan
menonaktifkan login, bukan mengaktifkan fallback demo.

## Login dan keamanan

- Password admin privat disimpan sebagai hash PBKDF2-HMAC-SHA256 dengan 600.000
  iterasi dan perbandingan waktu-konstan. Password akun demo memang dipublikasikan.
- Akun demo publik tersedia secara bawaan dan memang bukan mekanisme proteksi data.
  Atur kredensial privat sebelum mengunggah atau memproses data rahasia.
- Streamlit Community Cloud menerima konfigurasi yang sama melalui **App settings →
  Secrets**, dalam section `[auth]`.
- Guard login melindungi seluruh halaman aplikasi, tetapi session state bukan pengganti
  autentikasi produksi. Untuk data sensitif/produksi, gunakan OAuth/SSO atau identity
  provider, HTTPS, kontrol akses server, dan kebijakan retensi data.
- Data upload hanya diproses di memori workspace sesi. Cache analisis memiliki TTL
  terbatas dan kunci unik per sesi; cache bukan penyimpanan permanen.

## Fitur dan metodologi

- Cover premium, login/logout, navigasi sidebar, status dataset, KPI aktual, dan reset
  workspace.
- Dashboard utama menampilkan KPI dan visualisasi yang bersumber langsung dari hasil
  Apriori (frequent itemsets, association rules, lift) dan K-Means (pelanggan, cluster,
  silhouette, serta profil segmen); hasil yang belum dijalankan ditampilkan sebagai
  belum tersedia, bukan angka perkiraan.
- Prediksi mengikuti fungsi tiap metode: Apriori merekomendasikan item dari basket
  berdasarkan association rules, K-Means menetapkan profil RFM baru ke cluster terlatih,
  dan BI memproyeksikan penjualan bersih, transaksi, atau unit per bulan hingga 12 bulan
  menggunakan tren linear atau rata-rata bergerak 3 bulan. Forecast BI adalah baseline
  non-musiman, bukan jaminan hasil aktual. Profiling, preprocessing, dan validasi tetap
  bersifat diagnostik, bukan algoritma forecast.
- Upload CSV/XLSX/XLS (maksimum 100 MB), pemilihan sheet Excel, validasi format, dan
  preview.
- Profiling dimensi, tipe kolom, missing values, duplikasi, statistik, pencilan, dan
  korelasi.
- Preprocessing yang dapat diaudit. Imputasi numerik (median/mean) dan kategori (mode)
  opsional; default-nya mempertahankan missing values. Kolom ID/tanggal tidak diimputasi.
- Audit aturan bisnis dan log perubahan sebelum/sesudah.
- Apriori dengan `mlxtend`, fallback Pandas, support/confidence/lift, dan catatan
  relaksasi threshold otomatis.
- Segmentasi RFM/K-Means, evaluasi elbow/silhouette, profil dan visualisasi cluster.
- BI dengan filter tanggal/wilayah, revenue trend, produk/wilayah, dan segmen.
- Rekomendasi berdasarkan data aktual; laporan Excel dan PDF yang dapat diunduh.
- Grafik Plotly interaktif dengan hover; setiap visual menyediakan empty-state saat
  kolom/hasil terkait tidak ada.

Baris identik saja yang dihapus sebagai duplikasi. Outlier dan nilai tidak valid
ditandai untuk ditinjau, tidak otomatis dihapus. Net sales merupakan agregasi awal dari
kolom total yang terdeteksi; periksa definisi revenue/diskon bisnis sebelum pelaporan.

## Upload ke GitHub

1. Pastikan `.streamlit/secrets.toml` dan file dataset privat tidak masuk commit
   (`git status --short` harus diperiksa).
2. Buat repository GitHub (private jika sesuai kebijakan), lalu dari folder proyek:

   ```powershell
   git add .
   git commit -m "Build premium Streamlit retail intelligence app"
   git branch -M main
   git remote add origin https://github.com/USERNAME/REPOSITORY.git
   git push -u origin main
   ```

   Jika remote sudah dikonfigurasi, lewati `git remote add origin`.
3. Jangan menaruh credential, secrets, atau dataset privat pada repository.

## Hosting

### Streamlit Community Cloud

1. Push proyek ke GitHub dan masuk ke Streamlit Community Cloud.
2. Pilih **Create app**, repository/branch, lalu set **Main file path** ke
   `streamlit_app.py`.
3. Secara bawaan aplikasi memakai akun demo publik. Untuk menggantinya, masukkan
   `[auth]` berisi `username`, `password_salt`, dan `password_hash` pada
   **Advanced settings → Secrets**.
4. Deploy dan uji cover, login, upload, analisis, serta download. Re-deploy dapat
   menghapus workspace in-memory; simpan hasil penting secara lokal.

### Render

`render.yaml` menyediakan perintah start Streamlit dengan akun demo publik. Untuk
menggantinya, atur `APP_USERNAME`, `APP_PASSWORD_SALT`, dan `APP_PASSWORD_HASH` pada
pengaturan service. Gunakan HTTPS dan jangan mengandalkan filesystem sementara untuk
menyimpan data upload.

## Checklist pengujian

Jalankan seluruh skrip dari terminal yang sama dengan virtual environment aktif:

```powershell
python tests/test_cover.py
python tests/smoke_test.py
python tests/test_apriori_kmeans.py
python tests/verify_render.py
python tests/test_deployment.py
```

- `test_cover.py`: landing, login/logout, validasi password, dan pembatasan akses modul.
- `smoke_test.py`: dataset contoh, analisis, Apriori, K-Means, Excel, dan PDF.
- `test_apriori_kmeans.py`: threshold, fallback, audit, serta metadata segmentasi.
- `verify_render.py`: Plotly figures, filter/empty-state, dan semua halaman Streamlit.
- `test_deployment.py`: dependencies, entry point, config, dan tidak ada Flask runtime.
