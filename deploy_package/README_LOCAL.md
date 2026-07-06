# Cara Menjalankan Aplikasi Skrining Insomnia (ISI) Secara Lokal

Aplikasi ini bisa dijalankan langsung dari laptop kamu sendiri, tanpa GitHub,
tanpa Colab, dan tanpa perlu online setelah instalasi selesai. Cocok kalau
kamu belum mau publikasikan project ini.

## Langkah 1 - Pastikan Python sudah terinstall
Kalau belum ada Python di laptop, download & install dari https://python.org
(saat install, centang opsi "Add Python to PATH").

## Langkah 2 - Buka folder ini lewat Command Prompt / Terminal
Extract ZIP ini ke satu folder, lalu buka Command Prompt (Windows) atau
Terminal (Mac/Linux), arahkan ke folder tersebut. Contoh (Windows):

    cd Downloads\deploy_package

## Langkah 3 - Install semua library yang dibutuhkan (cukup sekali)

    pip install -r requirements.txt

## Langkah 4 - Jalankan aplikasinya

    streamlit run app.py

Browser akan otomatis terbuka di http://localhost:8501 dengan aplikasi
skrining insomnia siap dipakai.

## Catatan
- File model_svm_best.pkl dan scaler.pkl WAJIB ada di folder yang sama
  dengan app.py, karena aplikasi hanya me-load model ini (tidak training ulang).
- Setiap mau pakai lagi, cukup ulangi Langkah 2 dan 4 saja
  (Langkah 3 cukup sekali di awal, tidak perlu diulang).
- Aplikasi ini hanya bisa diakses dari laptop kamu sendiri (localhost).
  Kalau nanti ingin dibagikan ke orang lain tanpa mereka install apa pun,
  baru pertimbangkan deploy online (GitHub + Streamlit Community Cloud,
  bisa diset private juga kalau perlu).
