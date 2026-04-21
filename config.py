# =============================================================
# config.py — Konfigurasi Project Klasifikasi Berita NLP
# =============================================================

# Path dataset
DATASET_PATH = "news_classifier/data/final_merge_dataset.csv"

# Output
OUTPUT_DIR        = "news_classifier/outputs"
MODEL_PATH        = "news_classifier/outputs/model_nb.pkl"
LABELED_DATA_PATH = "news_classifier/outputs/dataset_berlabel.csv"

# Sampling
SOURCES    = ["detik", "kompas", "tempo"]
N_PER_SRC  = 2000

# Label / kategori
CATEGORIES = ["politik", "ekonomi", "teknologi"]

# Warna visualisasi (sederhana, tidak mencolok)
PALETTE = {
    "politik"   : "steelblue",
    "ekonomi"   : "mediumseagreen",
    "teknologi" : "sandybrown",
}

# TF-IDF & Model
TFIDF_MAX_FEATURES = 5000
TFIDF_NGRAM_RANGE  = (1, 2)
TFIDF_MIN_DF       = 2
NB_ALPHA           = 0.5
TEST_SIZE          = 0.2
RANDOM_STATE       = 42

# Keyword pelabelan
POLITIK_KEYWORDS = [
    "pemilu", "pilkada", "pilpres", "presiden", "wakil presiden",
    "dpr", "dprd", "mpr", "partai", "koalisi", "menteri", "gubernur",
    "bupati", "walikota", "pdip", "pdi-p", "pdi perjuangan", "gerindra",
    "golkar", "demokrat", "pkb", "nasdem", "pks", "pan", "kabinet",
    "caleg", "kpu", "bawaslu", "parpol", "legislatif", "eksekutif",
    "politik", "prabowo", "jokowi", "megawati", "anies", "ganjar",
    "gibran", "ahok", "hasto", "sby", "pramono", "ridwan kamil",
    "mahfud", "kapolri", "panglima tni", "konstitusi", "undang-undang",
    "ruu ", "perda", "sidang paripurna", "fraksi", "oposisi", "korupsi",
    "kpk", "kejaksaan", "mahkamah", "pilgub", "kampanye", "debat capres",
    "capres", "cawapres", "tni", "polri", "pilgubernur", "pemilihan",
    "dewan", "hut tni", "reformasi", "demokrasi", "polda",
    "pilkada jakarta", "pilkada 2024",
]

EKONOMI_KEYWORDS = [
    "ekonomi", "inflasi", "rupiah", "kurs dollar", "investasi", "gdp",
    "pertumbuhan ekonomi", "pertumbuhan-ekonomi", "saham", "ihsg",
    "obligasi", "ekspor", "impor", "umkm", "bank indonesia",
    "bank-indonesia", "keuangan", "anggaran", "pajak", "subsidi",
    "komoditas", "bumn", "apbn", "apbd", "fiskal", "moneter", "bursa",
    "industri", "perdagangan", "bisnis", "modal kerja", "kredit",
    "pinjaman", "bi rate", "ojk", "kemenkeu", "suku bunga", "bbm",
    "bahan bakar", "pangan", "beras", "bulog", "phk", "buruh",
    "tenaga kerja", "upah", "umr", "reksa dana", "asuransi", "perbankan",
    "tarif", "bea cukai", "devisa", "danantara", "efisiensi anggaran",
    "harga emas", "harga-emas", "impor gula", "bank mandiri",
    "bank-mandiri", "memo-bisnis", "kerugian negara", "industri rokok",
    "industri migas", "said iqbal", "phk massal", "tarif impor",
    "nota keuangan",
]

TEKNOLOGI_KEYWORDS = [
    "teknologi", "digital", "artificial intelligence", "internet",
    "software", "hardware", "blockchain", "e-commerce", "ecommerce",
    "siber", "inovasi", "cloud", "robotik", "gadget", "smartphone",
    "jaringan", "iot", "kominfo", "cybersecurity", "machine learning",
    "platform", "tiktok", "google", "microsoft", "apple", "samsung",
    "telkom", "indosat", "xl axiata", "gojek", "tokopedia", "bukalapak",
    "shopee", "data pribadi", "privasi data", "kecerdasan buatan",
    "transformasi digital", "aplikasi", "kripto", "nft", "metaverse",
    "5g", "fiber optik", "whatsapp", "instagram", "youtube", "facebook",
    "twitter", "media sosial", "ojek online", "ojek-online", "judi online",
    "judi-online", "komdigi", "komputasi", "startup", "fintech",
    "perlindungan data", "asean digital",
]

# Stopwords Bahasa Indonesia
STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "untuk", "dengan", "ini", "itu",
    "adalah", "tidak", "akan", "juga", "sudah", "telah", "ada", "dalam",
    "pada", "atau", "oleh", "karena", "sehingga", "agar", "supaya", "namun",
    "tetapi", "tapi", "jika", "bila", "seperti", "bahwa", "para", "tersebut",
    "mereka", "kami", "kita", "saya", "anda", "ia", "dia", "nya", "pun",
    "pula", "lagi", "saja", "hingga", "sampai", "maka", "hanya", "lebih",
    "sangat", "sekali", "lain", "semua", "bisa", "dapat", "hal", "cara",
    "satu", "dua", "tiga", "setelah", "sebelum", "antara", "melalui",
    "tanpa", "bagi", "serta", "maupun", "selain", "masih", "sedang", "belum",
    "seluruh", "setiap", "berbagai", "beberapa", "banyak", "sedikit", "saat",
    "waktu", "tahun", "bulan", "hari", "kata", "ujar", "ungkap", "tutur",
    "jelas", "sebut", "dikutip", "dilansir", "menurut", "berdasarkan",
    "disampaikan", "menyatakan", "mengatakan", "menambahkan", "menuturkan",
    "kompas", "detik", "tempo", "jakarta", "indonesia", "nasional",
    "siap", "mau", "perlu", "harus", "wajib", "baik", "besar", "kecil",
    "baru", "lama", "sama", "berbeda", "penting",
}
