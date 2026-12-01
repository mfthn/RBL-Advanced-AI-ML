# Ringkasan Arsitektur & Spesifikasi Model

Dokumen ini merangkum detail arsitektur serta konfigurasi dari tiga model/eksperimen yang telah dibuat, termasuk penyesuaian dimensi *embedding* standar DistilBERT untuk Model 2 dan Model 3.

## 1. Model Fase 1 (Baseline / Eksperimen Awal)

* **Nama / Identifier:** `Phase1Model` *(Baseline)*
* **Tujuan:** Membangun *baseline* klasifikasi teks dengan arsitektur ringan dan ukuran kosakata (*vocabulary*) terbatas.
* **Konfigurasi Utama:**
  * **Ukuran Vocabulary (`vocab_size`):** `18.849` token
  * **Dimensi Embedding (`embed_dim`):** `128`
  * **Arsitektur Inti:** Embedding + Encoder / Pooling sederhana
  * **Classifier Head:** Single Linear Layer (`classifier.weight`, `classifier.bias`)
* **Catatan:** Cocok untuk pengujian cepat pipeline data, namun memiliki kapasitas representasi kosakata dan dimensi vektor yang lebih kecil dibandingkan fase berikutnya.

## 2. Model Fase 2 (Transformer + Multi-Layer Classifier — `phase2_best`)

* **Nama / Identifier:** `Phase2Model` (`phase2_best`)
* **Ukuran File Checkpoint:** ~`26 MB`
* **Tujuan:** Meningkatkan performa klasifikasi melalui perluasan kosakata, blok Transformer berlapis dengan dimensi standar DistilBERT, serta *classifier head* bertingkat.
* **Konfigurasi Utama:**
  * **Ukuran Vocabulary (`vocab_size`):** `50.000` token
  * **Dimensi Embedding (`embed_dim`):** `768` *(standar DistilBERT)*
  * **Encoder / Backbone:**
    * Transformer Encoder (teridentifikasi lapisan `transformer.layers.0`, `transformer.layers.1`)
    * Normalisasi: `layer_norm`
  * **Pooling:** Standard Pooling (tanpa parameter `pooler.attention_weights`)
  * **Classifier Head (`nn.Sequential`):**
    * `classifier.0` (`Linear` + aktivasi/dropout pada indeks 1–2)
    * `classifier.3` (`Linear` + aktivasi/dropout pada indeks 4–5)
    * `classifier.6` (`Linear` output layer)
* **Catatan Penting saat Load Model:**
  * Pastikan `vocab_size` diinisialisasi ke `50000` (bukan `18849`) dan dimensi *embedding* sesuai dengan konfigurasi *checkpoint* yang dimuat.
  * Definisi `self.classifier` wajib menggunakan `nn.Sequential` dengan urutan layer yang sesuai (`0`, `3`, `6`) agar tidak terjadi `RuntimeError` pada `load_state_dict()`.

## 3. Model Fase 3 (Varian Attention Pooling / Fine-Tuned Model)

* **Nama / Identifier:** `Phase3Model` / Varian Arsitektur Alternatif
* **Tujuan:** Eksplorasi mekanisme *attention pooling* di atas representasi berdimensi standar DistilBERT dengan *classifier head* yang lebih sederhana untuk membandingkan stabilitas serta akurasi generalisasi.
* **Konfigurasi Utama:**
  * **Ukuran Vocabulary (`vocab_size`):** `18.849` – `50.000` token *(sesuai konfigurasi tokenizer)*
  * **Dimensi Embedding (`embed_dim`):** `768` *(standar DistilBERT)*
  * **Pooling Layer:** Custom Attention Pooling (`pooler.attention_weights.weight`, `pooler.attention_weights.bias`)
  * **Classifier Head:** Single Linear Layer (`classifier.weight`, `classifier.bias`)
* **Catatan:** Memiliki lapisan *attention pooling* khusus sehingga struktur *state dictionary*-nya berbeda dari `Phase2Model` yang menggunakan *classifier* bertingkat tanpa *attention pooler*.

## Tabel Perbandingan Singkat

| Komponen | Model 1 (Baseline) | Model 2 (`phase2_best`) | Model 3 (Attention Pooling) |
| :--- | :--- | :--- | :--- |
| **Vocab Size** | `18.849` | `50.000` | `18.849` / Disesuaikan |
| **Embedding Dim** | `128` | `768` *(DistilBERT)* | `768` *(DistilBERT)* |
| **Backbone** | Dasar / Encoder Ringan | Transformer (`layers.0`, `layers.1` + `layer_norm`) | Transformer + Attention Pooler |
| **Pooler Weights** | Tidak ada | Tidak ada | `pooler.attention_weights` |
| **Classifier** | Single `nn.Linear` | `nn.Sequential` (`0`, `3`, `6`) | Single `nn.Linear` |