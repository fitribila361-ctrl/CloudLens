import io
import os
import random
from typing import Dict, List, Optional, Tuple

from PIL import Image
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms

# ==========================================
# KONFIGURASI HALAMAN & IDENTITAS APLIKASI
# ==========================================
st.set_page_config(
    page_title="CloudLens — Klasifikasi Awan & Edukasi Cuaca",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CLASSES = ["Cumulus", "Stratus", "Cirrus", "Nimbus"]

CLOUD_INFO: Dict[str, Dict[str, str]] = {
    "Cumulus": {
        "icon": "☁️",
        "ringkas": "Awan gumpalan putih cerah",
        "ciri": "Bentuk menggumpal seperti kapas atau kembang kol dengan dasar cukup rata dan warna putih terang di bawah sinar matahari.",
        "cuaca": "Umumnya menandakan cuaca cerah hingga berawan ringan. Namun jika terus tumbuh menjulang ke atas, perhatikan potensi perubahan cuaca di sore hari.",
        "saran": "Cocok untuk aktivitas luar ruangan, perjalanan, atau menjemur pakaian—tetap pantau kondisi langit bila awan makin menebal.",
    },
    "Stratus": {
        "icon": "🌫️",
        "ringkas": "Lapisan kelabu rendah & merata",
        "ciri": "Membentuk lapisan tipis atau tebal yang rata seperti selimut kelabu di ketinggian rendah, kadang menyerupai kabut tipis di dataran tinggi.",
        "cuaca": "Sering berkaitan dengan langit mendung merata, udara sejuk, dan peluang gerimis ringan atau kabut.",
        "saran": "Siapkan payung atau jaket tipis jika beraktivitas di luar, dan berhati-hatilah saat berkendara jika jarak pandang menurun.",
    },
    "Cirrus": {
        "icon": "🌬️",
        "ringkas": "Serat tipis putih di langit tinggi",
        "ciri": "Terlihat halus, berserat, atau seperti sapuan kuas putih tipis di ketinggian atas dengan tepi yang tampak lembut.",
        "cuaca": "Biasanya menandakan cuaca cerah saat ini, tetapi terkadang menjadi tanda awal perubahan pola cuaca dalam beberapa jam ke depan.",
        "saran": "Aman untuk kegiatan luar ruangan saat ini, namun tetap cek prakiraan cuaca harian jika ada rencana perjalanan jauh.",
    },
    "Nimbus": {
        "icon": "🌧️",
        "ringkas": "Awan gelap tebal pembawa hujan",
        "ciri": "Berwarna kelabu gelap hingga kehitaman dengan massa yang tebal dan padat sehingga menghalangi cahaya matahari.",
        "cuaca": "Berpotensi kuat membawa hujan sedang hingga lebat, angin kencang, atau kondisi cuaca yang kurang bersahabat.",
        "saran": "Sebaiknya tunda atau sesuaikan aktivitas luar ruangan, siapkan perlengkapan hujan, dan cari tempat berteduh yang aman.",
    },
}

WEIGHT_CANDIDATES = [
    "smartsky_mobilenetv2.pth",
    "/content/drive/MyDrive/smartsky_mobilenetv2.pth",
]


# ==========================================
# GAYA VISUAL (TEMA LANGIT BIRU & KARTU)
# ==========================================
def apply_cloud_theme() -> None:
  st.markdown(
      """
        <style>
        /* Latar belakang langit biru cerah berawan */
        .stApp {
            background:
                radial-gradient(circle at 18% 16%, rgba(255, 255, 255, 0.92) 0%, rgba(255, 255, 255, 0.55) 16%, rgba(255, 255, 255, 0) 34%),
                radial-gradient(circle at 78% 12%, rgba(255, 255, 255, 0.95) 0%, rgba(255, 255, 255, 0.60) 18%, rgba(255, 255, 255, 0) 38%),
                radial-gradient(circle at 52% 28%, rgba(255, 255, 255, 0.75) 0%, rgba(255, 255, 255, 0) 30%),
                radial-gradient(circle at 12% 85%, rgba(255, 255, 255, 0.88) 0%, rgba(255, 255, 255, 0.45) 20%, rgba(255, 255, 255, 0) 42%),
                radial-gradient(circle at 86% 82%, rgba(255, 255, 255, 0.90) 0%, rgba(255, 255, 255, 0.50) 22%, rgba(255, 255, 255, 0) 45%),
                linear-gradient(180deg, #4fa3e3 0%, #8bc8f6 52%, #cfeaff 100%);
            background-attachment: fixed;
        }

        /* Sidebar biru lembut yang mudah diklik */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #b8dcf8 0%, #dceefb 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.7);
        }

        [data-testid="stSidebar"] * {
            color: #102a43;
        }

        /* Kartu utama putih di tengah */
        .cloud-hero-card {
            background: rgba(255, 255, 255, 0.94);
            backdrop-filter: blur(8px);
            border-radius: 22px;
            padding: 36px 38px;
            box-shadow: 0 18px 45px rgba(16, 42, 67, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.9);
            margin-bottom: 20px;
        }

        .cloud-title {
            font-size: 2.5rem;
            font-weight: 800;
            color: #102a43;
            line-height: 1.15;
            margin-bottom: 10px;
        }

        .cloud-title span {
            color: #1d78c1;
        }

        .cloud-subtitle {
            font-size: 1.12rem;
            font-weight: 600;
            color: #243b53;
            margin-bottom: 12px;
        }

        .cloud-desc {
            font-size: 0.98rem;
            color: #486581;
            line-height: 1.6;
            margin-bottom: 24px;
        }

        /* 4 kartu kelas awan */
        .cloud-mini-card {
            background: #f8fcff;
            border: 1.5px solid #90cdf4;
            border-radius: 14px;
            padding: 14px 12px;
            text-align: center;
            height: 100%;
            box-shadow: 0 4px 12px rgba(29, 120, 193, 0.08);
        }

        .cloud-mini-icon {
            font-size: 1.45rem;
            margin-bottom: 4px;
        }

        .cloud-mini-name {
            font-size: 0.98rem;
            font-weight: 700;
            color: #102a43;
            margin-bottom: 4px;
        }

        .cloud-mini-desc {
            font-size: 0.82rem;
            color: #486581;
            line-height: 1.35;
        }

        /* Kartu konten sekunder */
        .cloud-panel {
            background: rgba(255, 255, 255, 0.93);
            border-radius: 18px;
            padding: 24px 26px;
            box-shadow: 0 12px 30px rgba(16, 42, 67, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.85);
            margin-bottom: 18px;
            color: #102a43;
        }

        /* Tombol utama biru cerah */
        div.stButton > button {
            background: linear-gradient(90deg, #1e88e5 0%, #29a3f7 100%);
            color: #ffffff;
            font-weight: 700;
            letter-spacing: 0.4px;
            border: none;
            border-radius: 10px;
            padding: 0.65rem 1.2rem;
            box-shadow: 0 6px 16px rgba(30, 136, 229, 0.3);
        }

        div.stButton > button:hover {
            background: linear-gradient(90deg, #1565c0 0%, #1e88e5 100%);
            color: #ffffff;
        }
        </style>
        """,
      unsafe_allow_html=True,
  )


# ==========================================
# PEMUATAN MODEL & PREDIKSI
# ==========================================
def find_weight_file() -> Optional[str]:
  for path in WEIGHT_CANDIDATES:
    if os.path.exists(path):
      return path
  return None


@st.cache_resource
def load_cloud_model(weight_path: Optional[str]) -> Optional[nn.Module]:
  if not weight_path:
    return None
  model = models.mobilenet_v2(weights=None)
  in_features = model.classifier[1].in_features
  model.classifier[1] = nn.Linear(in_features, len(CLASSES))
  state = torch.load(weight_path, map_location="cpu")
  if isinstance(state, dict) and "state_dict" in state:
    state = state["state_dict"]
  model.load_state_dict(state)
  model.eval()
  return model


def predict_cloud(
    image: Image.Image, model: Optional[nn.Module]
) -> Tuple[str, Dict[str, float], bool]:
  rgb_img = image.convert("RGB")
  if model is not None:
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        ),
    ])
    tensor_img = preprocess(rgb_img).unsqueeze(0)
    with torch.no_grad():
      logits = model(tensor_img)
      probs = torch.softmax(logits, dim=1).squeeze(0).tolist()
    prob_map = {cls: float(p) for cls, p in zip(CLASSES, probs)}
    top_class = max(prob_map, key=prob_map.get)
    return top_class, prob_map, True

  # Mode pratinjau jika file bobot (.pth) belum tersedia di lingkungan aplikasi
  img_array = rgb_img.resize((64, 64))
  pixels = list(img_array.getdata())
  avg_r = sum(p[0] for p in pixels) / len(pixels)
  avg_g = sum(p[1] for p in pixels) / len(pixels)
  avg_b = sum(p[2] for p in pixels) / len(pixels)
  brightness = (avg_r + avg_g + avg_b) / 3.0

  rng = random.Random(int(avg_r * 13 + avg_g * 29 + avg_b * 47))
  raw_scores = {cls: 0.1 + rng.random() * 0.25 for cls in CLASSES}
  if brightness < 105:
    raw_scores["Nimbus"] += 0.75
  elif avg_b - avg_r > 28 and brightness > 145:
    raw_scores["Cumulus"] += 0.75
  elif 105 <= brightness <= 165:
    raw_scores["Stratus"] += 0.65
  else:
    raw_scores["Cirrus"] += 0.65

  total = sum(raw_scores.values())
  prob_map = {cls: val / total for cls, val in raw_scores.items()}
  top_class = max(prob_map, key=prob_map.get)
  return top_class, prob_map, False


# ==========================================
# INISIALISASI STATE
# ==========================================
if "menu" not in st.session_state:
  st.session_state.menu = "Beranda"
if "history" not in st.session_state:
  st.session_state.history = []

apply_cloud_theme()
weight_path = find_weight_file()
model = load_cloud_model(weight_path)

# ==========================================
# SIDEBAR NAVIGASI
# ==========================================
with st.sidebar:
  st.markdown("## ☁️ CloudLens")
  st.caption("Klasifikasi Awan & Edukasi Cuaca")
  st.divider()

  menu_options = ["Beranda", "Fitur", "Edukasi", "Tentang"]
  current_idx = (
      menu_options.index(st.session_state.menu)
      if st.session_state.menu in menu_options
      else 0
  )
  selected_menu = st.radio(
      "Pilih Menu",
      menu_options,
      index=current_idx,
  )
  if selected_menu != st.session_state.menu:
    st.session_state.menu = selected_menu
    st.rerun()

  st.divider()
  st.markdown("**4 Kategori Awan:**")
  st.markdown(
      "• **Cumulus** — Gumpalan cerah\n"
      "• **Stratus** — Lapisan rendah\n"
      "• **Cirrus** — Serat tinggi\n"
      "• **Nimbus** — Awan hujan"
  )
  if model is None:
    st.caption(
        "Status: Mode pratinjau aktif (file bobot `smartsky_mobilenetv2.pth` belum"
        " dimuat)."
    )
  else:
    st.caption("Status: Model terhubung.")


# ==========================================
# HALAMAN BERANDA
# ==========================================
if st.session_state.menu == "Beranda":
  _, center_col, _ = st.columns([0.12, 0.76, 0.12])
  with center_col:
    st.markdown(
        """
            <div class="cloud-hero-card">
                <div class="cloud-title">Selamat Datang di <span>CloudLens</span></div>
                <div class="cloud-subtitle">Kenali Tanda Langit &amp; Gambaran Cuaca Secara Praktis</div>
                <div class="cloud-desc">
                    Jelajahi kondisi langit bersama <strong>CloudLens</strong>. Unggah foto awan untuk melihat
                    klasifikasi ke dalam 4 kelompok utama, gambaran potensi cuaca, serta saran aktivitas sehari-hari.
                </div>
            """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    cards_data = [
        (
            c1,
            "☁️",
            "Cumulus",
            "Gumpalan putih cerah, cuaca cenderung bersahabat",
        ),
        (c2, "🌫️", "Stratus", "Lapisan kelabu rendah, mendung atau gerimis"),
        (c3, "🌬️", "Cirrus", "Serat tipis di langit tinggi, cerah hingga berubah"),
        (c4, "🌧️", "Nimbus", "Awan gelap tebal, potensi hujan perlu diwaspadai"),
    ]
    for col, icon, name, desc in cards_data:
      with col:
        st.markdown(
            f"""
                    <div class="cloud-mini-card">
                        <div class="cloud-mini-icon">{icon}</div>
                        <div class="cloud-mini-name">{name}</div>
                        <div class="cloud-mini-desc">{desc}</div>
                    </div>
                    """,
            unsafe_allow_html=True,
        )

    st.write("")
    if st.button("MULAI CEK AWAN SEKARANG", use_container_width=True):
      st.session_state.menu = "Fitur"
      st.rerun()

    st.markdown(
        """
                <div style="text-align:center; margin-top:14px; font-size:0.85rem; color:#627d98;">
                    4 Kelas Utama: Cumulus • Stratus • Cirrus • Nimbus
                </div>
            </div>
            """,
        unsafe_allow_html=True,
    )


# ==========================================
# HALAMAN FITUR (KLASIFIKASI FOTO AWAN)
# ==========================================
elif st.session_state.menu == "Fitur":
  st.markdown(
      """
        <div class="cloud-panel">
            <h2 style="margin-top:0; color:#102a43;">🔎 Uji Foto Awan — CloudLens</h2>
            <p style="color:#486581; margin-bottom:0;">
                Unggah foto awan di langit untuk melihat hasil prediksi kelas, tingkat keyakinan, gambaran cuaca, dan saran aktivitas.
            </p>
        </div>
        """,
      unsafe_allow_html=True,
  )

  uploaded_file = st.file_uploader(
      "Pilih gambar awan (JPG, JPEG, atau PNG)",
      type=["jpg", "jpeg", "png"],
  )

  if uploaded_file is not None:
    image = Image.open(io.BytesIO(uploaded_file.getvalue()))
    left_col, right_col = st.columns([1, 1.25])

    with left_col:
      st.markdown('<div class="cloud-panel">', unsafe_allow_html=True)
      st.image(image, caption="Foto Awan yang Diunggah", use_container_width=True)
      st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
      top_class, prob_map, is_real_model = predict_cloud(image, model)
      confidence = prob_map[top_class] * 100
      info = CLOUD_INFO[top_class]

      st.markdown('<div class="cloud-panel">', unsafe_allow_html=True)
      st.markdown(f"### {info['icon']} Prediksi: **{top_class}**")
      st.metric("Tingkat Keyakinan", f"{confidence:.1f}%")
      st.markdown(f"**Gambaran Cuaca:** {info['cuaca']}")
      st.markdown(f"**Saran Praktis:** {info['saran']}")

      if not is_real_model:
        st.info(
            "Menampilkan hasil mode pratinjau karena file bobot"
            " `smartsky_mobilenetv2.pth` belum tersedia di folder aplikasi."
        )
      st.markdown("</div>", unsafe_allow_html=True)

      st.markdown('<div class="cloud-panel">', unsafe_allow_html=True)
      st.markdown("**Probabilitas 4 Kelas**")
      st.bar_chart({k: round(v * 100, 2) for k, v in prob_map.items()})
      st.markdown("</div>", unsafe_allow_html=True)

    entry = {
        "Nama File": uploaded_file.name,
        "Prediksi": top_class,
        "Keyakinan (%)": round(confidence, 1),
    }
    if not st.session_state.history or st.session_state.history[-1] != entry:
      st.session_state.history.append(entry)

  if st.session_state.history:
    st.markdown('<div class="cloud-panel">', unsafe_allow_html=True)
    st.markdown("### 📋 Riwayat Uji Coba Sesi Ini")
    st.dataframe(st.session_state.history, use_container_width=True)
    if st.button("Bersihkan Riwayat"):
      st.session_state.history = []
      st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


# ==========================================
# HALAMAN EDUKASI
# ==========================================
elif st.session_state.menu == "Edukasi":
  st.markdown(
      """
        <div class="cloud-panel">
            <h2 style="margin-top:0; color:#102a43;">📚 Edukasi 4 Jenis Awan Utama</h2>
            <p style="color:#486581; margin-bottom:0;">
                Pelajari ciri visual, potensi cuaca, dan saran aktivitas untuk tiap kelompok awan.
            </p>
        </div>
        """,
      unsafe_allow_html=True,
  )

  for cls_name in CLASSES:
    item = CLOUD_INFO[cls_name]
    st.markdown(
        f"""
            <div class="cloud-panel">
                <h3 style="margin-top:0; color:#1d78c1;">{item['icon']} {cls_name} — <span style="font-weight:500; color:#334e68;">{item['ringkas']}</span></h3>
                <p><strong>Ciri Visual:</strong> {item['ciri']}</p>
                <p><strong>Potensi Cuaca:</strong> {item['cuaca']}</p>
                <p style="margin-bottom:0;"><strong>Saran Aktivitas:</strong> {item['saran']}</p>
            </div>
            """,
        unsafe_allow_html=True,
    )

  st.markdown('<div class="cloud-panel">', unsafe_allow_html=True)
  st.markdown("### 🌤️ Latihan Singkat Tebak Tanda Langit")
  pertanyaan = (
      "Jika kamu melihat awan kelabu gelap dan tebal yang menutupi langit"
      " serta berpotensi membawa hujan, jenis awan apa yang paling sesuai?"
  )
  jawaban_user = st.radio(
      pertanyaan,
      ["Pilih jawaban...", "Cumulus", "Stratus", "Cirrus", "Nimbus"],
  )
  if jawaban_user != "Pilih jawaban...":
    if jawaban_user == "Nimbus":
      st.success(
          "Tepat! **Nimbus** identik dengan awan tebal gelap yang berpotensi"
          " menurunkan hujan."
      )
    else:
      st.warning(
          f"Kurang tepat untuk ciri tersebut. Coba perhatikan kembali ciri"
          f" **Nimbus** (awan gelap tebal pembawa hujan) dibanding"
          f" **{jawaban_user}**."
      )
  st.markdown("</div>", unsafe_allow_html=True)


# ==========================================
# HALAMAN TENTANG
# ==========================================
elif st.session_state.menu == "Tentang":
  st.markdown(
      """
        <div class="cloud-panel">
            <h2 style="margin-top:0; color:#102a43;">ℹ️ Tentang CloudLens</h2>
            <p style="color:#486581;">
                <strong>CloudLens</strong> dikembangkan untuk membantu pengguna mengenali jenis awan dari foto langit
                ke dalam 4 kelas utama (<strong>Cumulus</strong>, <strong>Stratus</strong>, <strong>Cirrus</strong>, dan <strong>Nimbus</strong>)
                sebagai informasi edukatif awal mengenai kondisi cuaca.
            </p>
            <p style="color:#486581; margin-bottom:0;">
                <strong>Catatan Penggunaan:</strong> Hasil klasifikasi dan saran pada aplikasi ini bersifat edukatif dan
                informasi awal, sehingga bukan pengganti peringatan resmi atau prakiraan cuaca meteorologi.
            </p>
        </div>
        """,
      unsafe_allow_html=True,
  )
