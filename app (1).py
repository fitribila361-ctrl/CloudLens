import os
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

st.set_page_config(
    page_title="Klasifikasi Awan & Edukasi Cuaca",
    layout="wide",
)

INFO_CUACA = {
    "Cumulus": {
        "judul": "Cumulus (Awan Gumpalan - Cuaca Cerah / Mulus)",
        "singkat": "Gumpalan putih cerah berawan",
        "ciri": "Bentuk bergumpal seperti kapas atau kembang kol dengan dasar yang cukup rata dan langit cerah di sekitarnya.",
        "cuaca": "Umumnya menandakan cuaca cerah hingga berawan ringan yang cukup bersahabat.",
        "saran": "Cukup nyaman untuk beraktivitas di luar ruangan maupun menjemur pakaian. Tetap perhatikan saja kalau awannya mulai menebal dan menggelap.",
    },
    "Cirrus": {
        "judul": "Cirrus (Awan Serat Tipis Tinggi)",
        "singkat": "Serat halus tipis di lapisan tinggi",
        "ciri": "Terlihat seperti sapuan kuas, benang, atau serat tipis berwarna putih di ketinggian.",
        "cuaca": "Menunjukkan adanya awan tipis tinggi di langit; cuaca saat ini umumnya masih cerah, tetapi bisa menjadi tanda awal perubahan cuaca dalam beberapa jam ke depan.",
        "saran": "Aktivitas di luar masih bisa berjalan seperti biasa, namun ada baiknya sesekali memantau perkembangan langit bila awan mulai menebal.",
    },
    "Stratus": {
        "judul": "Stratus (Awan Lapisan Mendung)",
        "singkat": "Lapisan kelabu merata di langit",
        "ciri": "Membentuk lapisan datar dan merata berwarna keabu-abuan yang menutupi sebagian besar langit.",
        "cuaca": "Menandakan langit mendung berlapis yang berpotensi membawa gerimis atau hujan ringan.",
        "saran": "Sebaiknya bawa payung atau jas hujan saat keluar rumah, serta mulai perhatikan barang atau jemuran yang ada di luar.",
    },
    "Nimbus": {
        "judul": "Nimbus (Awan Hujan & Badai)",
        "singkat": "Awan gelap tebal atau menjulang",
        "ciri": "Tampak gelap, tebal, atau menjulang tinggi dengan nuansa kelabu pekat pada bagian bawahnya.",
        "cuaca": "Berkaitan dengan awan gelap tebal atau menjulang yang berpotensi memicu hujan lebat, petir, atau angin kencang.",
        "saran": "Lebih baik tingkatkan kewaspadaan, amankan barang di luar ruangan, dan tunda dulu kegiatan di luar yang belum mendesak sampai cuaca membaik.",
    },
}

DEFAULT_CLASSES = ["Cirrus", "Cumulus", "Nimbus", "Stratus"]

CANDIDATE_MODEL_PATHS = [
    "/content/drive/MyDrive/smartsky_mobilenetv2.pth",
    "smartsky_mobilenetv2.pth",
    "models/smartsky_mobilenetv2.pth",
]


def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


@st.cache_resource
def load_cloud_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = next((p for p in CANDIDATE_MODEL_PATHS if os.path.exists(p)), None)

    if model_path is None:
        return None, DEFAULT_CLASSES, device, None

    ckpt = torch.load(model_path, map_location=device)
    classes = ckpt.get("classes", DEFAULT_CLASSES)

    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(classes))
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device)
    model.eval()
    return model, classes, device, model_path


def predict_image(img: Image.Image, model, classes, device):
    rgb_img = img.convert("RGB")
    if model is None:
        probs = torch.tensor([0.15, 0.55, 0.10, 0.20])
        return "Cumulus", 0.55, {c: float(p) for c, p in zip(classes, probs)}, True

    tensor = get_transform()(rgb_img).unsqueeze(0).to(device)
    with torch.no_grad():
        scores = torch.softmax(model(tensor), dim=1)[0].cpu()

    conf, idx = torch.max(scores, dim=0)
    pred_label = classes[idx.item()]
    prob_dict = {classes[i]: float(scores[i].item()) for i in range(len(classes))}
    return pred_label, float(conf.item()), prob_dict, False


if "riwayat" not in st.session_state:
    st.session_state.riwayat = []

model, classes, device, loaded_path = load_cloud_model()

st.sidebar.title("Menu Utama")
menu = st.sidebar.radio(
    "Pilih Halaman",
    ["Beranda", "Fitur", "Edukasi", "Tentang"],
    label_visibility="collapsed",
)

st.sidebar.divider()
if loaded_path:
    st.sidebar.success("Model aktif: smartsky_mobilenetv2.pth")
else:
    st.sidebar.warning("File model belum ditemukan; mode pratinjau aktif.")

if menu == "Beranda":
    st.title("Klasifikasi Awan & Edukasi Cuaca")
    st.subheader("Membaca Tanda Langit & Potensi Cuaca Secara Praktis")
    st.write(
        "Aplikasi ini membantu mengenali tipe awan dari foto langit dan memberikan "
        "gambaran awal potensi cuaca beserta saran aktivitas sehari-hari."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Kategori Awan", "4 Kelas Utama")
        st.caption("Cumulus, Cirrus, Stratus, dan Nimbus")
    with col2:
        st.metric("Arsitektur AI", "MobileNetV2")
        st.caption("Dilatih dari dataset awan CCSN")
    with col3:
        st.metric("Fokus Utama", "Edukasi Awam")
        st.caption("Penjelasan cuaca & saran praktis")

    st.divider()
    st.markdown("### Ringkasan 4 Kelompok Awan")
    for _, info in INFO_CUACA.items():
        with st.expander(f"{info['judul']} - {info['singkat']}"):
            st.write(f"**Gambaran Cuaca:** {info['cuaca']}")
            st.write(f"**Saran Aktivitas:** {info['saran']}")

    st.info(
        "Catatan: Hasil merupakan gambaran awal berbasis visual awan untuk "
        "keperluan edukasi dan bukan pengganti prakiraan cuaca resmi."
    )

elif menu == "Fitur":
    st.title("Fitur Uji Foto Langit")
    st.write(
        "Unggah foto langit atau awan untuk melihat hasil klasifikasi tipe awan, "
        "gambaran cuaca, serta saran aktivitas."
    )

    uploaded_file = st.file_uploader(
        "Pilih gambar awan (JPG, JPEG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded_file is not None:
        img = Image.open(uploaded_file)
        col_img, col_res = st.columns([1, 1.3])

        with col_img:
            st.image(img, caption=uploaded_file.name, use_container_width=True)

        with col_res:
            pred_label, conf, prob_dict, is_preview = predict_image(
                img, model, classes, device
            )
            detail = INFO_CUACA.get(pred_label, INFO_CUACA["Cumulus"])

            if is_preview:
                st.caption(
                    "Menampilkan contoh alur hasil karena file model belum ditemukan."
                )

            st.markdown(f"### {detail['judul']}")
            st.metric("Tingkat Keyakinan Model", f"{conf * 100:.2f}%")
            st.write(f"**Gambaran Cuaca:** {detail['cuaca']}")
            st.write(f"**Saran:** {detail['saran']}")
            st.caption(
                "Catatan: Gambaran awal berbasis visual awan, bukan pengganti prakiraan resmi."
            )

        st.divider()
        st.markdown("#### Komposisi Probabilitas 4 Kelas")
        st.bar_chart(prob_dict)

        if st.button("Simpan ke Riwayat Sesi"):
            st.session_state.riwayat.append({
                "Nama File": uploaded_file.name,
                "Prediksi": pred_label,
                "Keyakinan (%)": round(conf * 100, 2),
                "Gambaran Cuaca": detail["cuaca"],
            })
            st.success("Hasil uji coba ditambahkan ke riwayat sesi.")

    if st.session_state.riwayat:
        st.divider()
        st.markdown("### Riwayat Uji Coba Sesi Ini")
        st.dataframe(st.session_state.riwayat, use_container_width=True)

elif menu == "Edukasi":
    st.title("Edukasi Mengenal Awan & Cuaca")
    st.write(
        "Memahami jenis awan membantu membaca tanda alam sederhana tanpa perlu "
        "menghafal istilah meteorologi yang rumit."
    )

    for _, info in INFO_CUACA.items():
        st.markdown(f"#### {info['judul']}")
        st.write(f"- **Ciri Visual:** {info['ciri']}")
        st.write(f"- **Potensi Cuaca:** {info['cuaca']}")
        st.write(f"- **Saran Praktis:** {info['saran']}")
        st.divider()

    st.markdown("### Latihan Singkat Tebak Tanda Langit")
    soal_list = [
        {
            "pertanyaan": "Langit tampak dipenuhi lapisan abu-abu merata dan mulai terasa gerimis ringan. Tipe awan apa yang paling sesuai?",
            "pilihan": ["Cumulus", "Cirrus", "Stratus", "Nimbus"],
            "jawaban": "Stratus",
            "penjelasan": "Stratus berbentuk lapisan kelabu merata yang sering berkaitan dengan langit mendung dan gerimis atau hujan ringan.",
        },
        {
            "pertanyaan": "Terlihat awan gelap tebal atau menjulang dengan suasana langit yang mulai pekat menjelang hujan deras. Tipe awan manakah ini?",
            "pilihan": ["Cumulus", "Cirrus", "Stratus", "Nimbus"],
            "jawaban": "Nimbus",
            "penjelasan": "Nimbus identik dengan awan tebal atau gelap yang berpotensi membawa hujan lebat, petir, atau angin kencang.",
        },
        {
            "pertanyaan": "Ada gumpalan awan putih cerah dengan langit biru di sekitarnya dan udara terasa nyaman. Apa tipe awannya?",
            "pilihan": ["Cumulus", "Cirrus", "Stratus", "Nimbus"],
            "jawaban": "Cumulus",
            "penjelasan": "Cumulus umumnya menandakan cuaca cerah hingga berawan ringan yang cukup bersahabat untuk aktivitas luar ruangan.",
        },
    ]

    idx_soal = st.selectbox(
        "Pilih Pertanyaan",
        range(len(soal_list)),
        format_func=lambda i: f"Pertanyaan {i + 1}",
    )
    soal = soal_list[idx_soal]
    pilihan_user = st.radio(soal["pertanyaan"], soal["pilihan"], key=f"kuis_{idx_soal}")

    if st.button("Cek Jawaban", key=f"cek_{idx_soal}"):
        if pilihan_user == soal["jawaban"]:
            st.success(f"Tepat ({soal['jawaban']}). {soal['penjelasan']}")
        else:
            st.info(f"Jawaban yang tepat adalah {soal['jawaban']}. {soal['penjelasan']}")

elif menu == "Tentang":
    st.title("Tentang Aplikasi")
    st.write(
        "Aplikasi web edukasi berbasis pembelajaran mesin yang mengklasifikasikan "
        "foto awan ke dalam empat kategori utama untuk membantu pengguna memahami "
        "gambaran awal cuaca."
    )

    st.markdown("### Informasi Teknis Proyek")
    st.write("- **Model Klasifikasi:** MobileNetV2 (PyTorch & Torchvision)")
    st.write("- **Sumber Dataset:** Cirrus Cumulus Stratus Nimbus (CCSN) Database")
    st.write("- **Pengelompokan Kelas:** 4 kelas utama (Cumulus, Cirrus, Stratus, Nimbus)")
    st.write("- **Antarmuka Aplikasi:** Streamlit")

    st.markdown("### Batasan Penggunaan")
    st.write(
        "Klasifikasi dilakukan berdasarkan visualisasi foto awan yang diunggah "
        "sehingga akurasinya dipengaruhi pencahayaan, sudut kamera, dan kejelasan "
    )
