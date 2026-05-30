"""AgriScan Gradio app for chilli leaf disease detection."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

import gradio as gr
import requests
import torch
from dotenv import load_dotenv
from PIL import Image, UnidentifiedImageError
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


APP_ROOT = Path(__file__).resolve().parent
load_dotenv(APP_ROOT / ".env")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = os.getenv(
    "OPENROUTER_MODEL",
    "qwen/qwen3-next-80b-a3b-instruct:free",
)

MODEL_CANDIDATES = [
    Path(os.getenv("MODEL_PATH", APP_ROOT / "model_cabai.pth")),
    APP_ROOT / "output" / "best_model.pth",
]
LABEL_MAPPING_CANDIDATES = [
    Path(os.getenv("LABEL_MAPPING_PATH", APP_ROOT / "label_mapping.json")),
    APP_ROOT / "output" / "label_mapping.json",
]

DEFAULT_CLASS_NAMES = [
    "Chilli __Whitefly",
    "Chilli __Yellowish",
    "Chilli__Anthracnos",
    "Chilli__Damping_Off",
    "Chilli__Leaf_Curl_Virus",
    "Chilli__Leaf_Spot",
    "Chilli__Veinal_Mottle_Virus",
    "Chilli___healthy",
]

DISPLAY_NAMES = {
    "Chilli __Whitefly": "Whitefly",
    "Chilli __Yellowish": "Yellowish",
    "Chilli__Anthracnos": "Anthracnose",
    "Chilli__Damping_Off": "Damping Off",
    "Chilli__Leaf_Curl_Virus": "Leaf Curl Virus",
    "Chilli__Leaf_Spot": "Leaf Spot",
    "Chilli__Veinal_Mottle_Virus": "Veinal Mottle Virus",
    "Chilli___healthy": "Healthy",
}

RECOMMENDATIONS = {
    "Chilli __Whitefly": (
        "Isolasi tanaman yang terserang, bersihkan gulma di sekitar tanaman, "
        "dan gunakan perangkap kuning. Jika serangan berat, gunakan insektisida "
        "sesuai dosis label dan rotasi bahan aktif."
    ),
    "Chilli __Yellowish": (
        "Periksa drainase, kelembapan, dan kecukupan nutrisi. Berikan pupuk "
        "berimbang, hindari penyiraman berlebih, dan pisahkan tanaman yang "
        "menunjukkan gejala menguning parah."
    ),
    "Chilli__Anthracnos": (
        "Buang bagian tanaman yang terinfeksi, hindari percikan air ke daun, "
        "atur jarak tanam agar sirkulasi udara baik, dan gunakan fungisida "
        "berbahan aktif sesuai anjuran setempat."
    ),
    "Chilli__Damping_Off": (
        "Gunakan media tanam steril, hindari kelembapan berlebih, kurangi "
        "kerapatan bibit, dan aplikasikan fungisida preventif pada area persemaian "
        "bila diperlukan."
    ),
    "Chilli__Leaf_Curl_Virus": (
        "Cabut tanaman dengan gejala berat, kendalikan vektor seperti kutu kebul, "
        "gunakan mulsa reflektif atau perangkap kuning, dan pilih benih/varietas "
        "yang lebih tahan jika tersedia."
    ),
    "Chilli__Leaf_Spot": (
        "Pangkas daun sakit, hindari penyiraman dari atas, jaga kebersihan lahan, "
        "dan gunakan fungisida protektif jika bercak menyebar cepat."
    ),
    "Chilli__Veinal_Mottle_Virus": (
        "Pisahkan tanaman bergejala, kendalikan serangga vektor, bersihkan gulma "
        "inang di sekitar lahan, dan gunakan bibit sehat untuk penanaman berikutnya."
    ),
    "Chilli___healthy": (
        "Daun terdeteksi sehat. Lanjutkan pemantauan rutin, jaga penyiraman dan "
        "pemupukan seimbang, serta periksa hama sejak dini."
    ),
}


def first_existing_path(paths: List[Path]) -> Path | None:
    for path in paths:
        if path.is_file():
            return path
    return None


def load_checkpoint(path: Path) -> Dict[str, Any]:
    try:
        checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=DEVICE)

    if isinstance(checkpoint, dict):
        return checkpoint

    raise ValueError("Format checkpoint tidak valid.")


def load_class_names(checkpoint: Dict[str, Any]) -> List[str]:
    if "class_to_idx" in checkpoint:
        class_to_idx = {
            class_name: int(index)
            for class_name, index in checkpoint["class_to_idx"].items()
        }
        return [
            class_name
            for class_name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])
        ]

    label_mapping_path = first_existing_path(LABEL_MAPPING_CANDIDATES)
    if label_mapping_path is not None:
        with label_mapping_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)

        class_to_idx = {
            class_name: int(index)
            for class_name, index in payload["class_to_idx"].items()
        }
        return [
            class_name
            for class_name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])
        ]

    return DEFAULT_CLASS_NAMES


def build_model(num_classes: int) -> nn.Module:
    model = efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


@lru_cache(maxsize=1)
def load_model() -> Tuple[nn.Module, List[str], Path]:
    model_path = first_existing_path(MODEL_CANDIDATES)
    if model_path is None:
        searched = "\n".join(str(path) for path in MODEL_CANDIDATES)
        raise FileNotFoundError(
            "File model tidak ditemukan. Upload model_cabai.pth ke root Space "
            f"atau set MODEL_PATH. Path yang dicari:\n{searched}"
        )

    checkpoint = load_checkpoint(model_path)
    class_names = load_class_names(checkpoint)
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    model = build_model(num_classes=len(class_names))
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model, class_names, model_path


def preprocess_image(image: Image.Image) -> torch.Tensor:
    if image is None:
        raise ValueError("Silakan unggah gambar daun cabai terlebih dahulu.")

    if not isinstance(image, Image.Image):
        raise TypeError("Input harus berupa gambar yang valid.")

    image = image.convert("RGB")
    transform = EfficientNet_B0_Weights.IMAGENET1K_V1.transforms()
    return transform(image).unsqueeze(0)


def format_confidence(probability: float) -> str:
    return f"{probability * 100:.2f}%"


def predict(image: Image.Image) -> Tuple[str, str, str, str]:
    try:
        model, class_names, _ = load_model()
        image_tensor = preprocess_image(image).to(DEVICE)

        with torch.no_grad():
            logits = model(image_tensor)
            probabilities = torch.softmax(logits, dim=1).squeeze(0)

        confidence, class_index = torch.max(probabilities, dim=0)
        raw_label = class_names[int(class_index.item())]
        display_label = DISPLAY_NAMES.get(raw_label, raw_label)
        confidence_value = float(confidence.item())
        recommendation = RECOMMENDATIONS.get(
            raw_label,
            "Belum ada rekomendasi spesifik untuk kelas ini. Periksa tanaman "
            "secara manual dan konsultasikan dengan penyuluh pertanian jika gejala berlanjut.",
        )

        return (
            display_label,
            format_confidence(confidence_value),
            recommendation,
            raw_label,
        )

    except (UnidentifiedImageError, OSError):
        return (
            "Gambar tidak valid",
            "0.00%",
            "File yang diunggah tidak dapat dibaca sebagai gambar. Coba unggah file JPG, PNG, atau WEBP yang jelas.",
            "",
        )
    except Exception as error:
        return (
            "Prediksi gagal",
            "0.00%",
            f"Terjadi error: {error}",
            "",
        )


def get_model_status() -> str:
    try:
        _, class_names, model_path = load_model()
        return (
            f"Model siap digunakan di `{DEVICE}`. "
            f"Memuat `{model_path.name}` dengan {len(class_names)} kelas."
        )
    except Exception as error:
        return f"Model belum siap: {error}"


def build_chat_system_prompt(predicted_label: str, confidence: str) -> str:
    label_name = DISPLAY_NAMES.get(predicted_label, predicted_label)
    base_recommendation = RECOMMENDATIONS.get(predicted_label, "")

    return (
        "Kamu adalah AgriScan Assistant, chatbot pendamping untuk aplikasi "
        "deteksi penyakit daun cabai. Jawab dalam Bahasa Indonesia yang jelas, "
        "praktis, dan tidak terlalu panjang. Berikan saran awal berbasis praktik "
        "budidaya cabai, tetapi jangan mengklaim diagnosis final. Jika pertanyaan "
        "membutuhkan kepastian lapangan, sarankan konsultasi dengan penyuluh atau "
        "ahli pertanian.\n\n"
        f"Hasil prediksi model terakhir: {label_name or 'belum ada'}.\n"
        f"Confidence model: {confidence or 'belum ada'}.\n"
        f"Rekomendasi dasar aplikasi: {base_recommendation or 'belum ada'}."
    )


def call_openrouter(messages: List[Dict[str, str]]) -> str:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return (
            "OPENROUTER_API_KEY belum ditemukan. Tambahkan API key di file .env "
            "atau di Hugging Face Space Secrets."
        )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": os.getenv("OPENROUTER_HTTP_REFERER", "https://huggingface.co/spaces"),
        "X-Title": os.getenv("OPENROUTER_APP_TITLE", "AgriScan"),
    }
    payload = {
        "model": OPENROUTER_MODEL,
        "messages": messages,
        "temperature": 0.4,
        "max_tokens": 450,
    }

    try:
        response = requests.post(
            OPENROUTER_API_URL,
            headers=headers,
            json=payload,
            timeout=60,
        )
        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            try:
                error_payload = response.json()
                metadata = error_payload.get("error", {}).get("metadata", {})
                retry_after = retry_after or metadata.get("retry_after_seconds")
            except ValueError:
                pass

            wait_message = (
                f" Tunggu sekitar {retry_after} detik lalu coba lagi."
                if retry_after
                else " Tunggu beberapa saat lalu coba lagi."
            )
            return (
                "OpenRouter sedang terkena rate limit untuk model gratis ini."
                f"{wait_message}"
            )

        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()
    except requests.exceptions.RequestException as error:
        return f"Gagal menghubungi OpenRouter: {error}"
    except (KeyError, IndexError, ValueError) as error:
        return f"Respons OpenRouter tidak sesuai format yang diharapkan: {error}"


def chat_with_agriscan(
    message: str,
    history: List[Dict[str, str]] | None,
    predicted_label: str,
    confidence: str,
) -> Tuple[List[Dict[str, str]], str]:
    history = history or []
    if not message or not message.strip():
        return history, ""

    system_prompt = build_chat_system_prompt(predicted_label, confidence)
    openrouter_messages = [{"role": "system", "content": system_prompt}]
    openrouter_messages.extend(history[-8:])
    openrouter_messages.append({"role": "user", "content": message.strip()})

    answer = call_openrouter(openrouter_messages)
    history = history + [
        {"role": "user", "content": message.strip()},
        {"role": "assistant", "content": answer},
    ]

    return history, ""


CUSTOM_CSS = """
.main-title {
    text-align: center;
    margin-bottom: 0.2rem;
}
.subtitle {
    text-align: center;
    color: #4b5563;
    max-width: 820px;
    margin: 0 auto 1.2rem auto;
}
.status-box {
    text-align: center;
    color: #166534;
    font-size: 0.92rem;
}
"""


with gr.Blocks(
    title="AgriScan",
) as demo:
    predicted_label_state = gr.State("")

    gr.Markdown(
        """
        <h1 class="main-title">AgriScan</h1>
        <p class="subtitle">
        Deteksi 7 penyakit daun cabai dan kondisi sehat menggunakan EfficientNet-B0.
        Unggah foto daun cabai yang jelas, lalu AgriScan akan menampilkan prediksi,
        confidence score, dan rekomendasi awal penanganan.
        </p>
        """
    )

    gr.Markdown(f"<p class='status-box'>{get_model_status()}</p>")

    with gr.Row(equal_height=True):
        with gr.Column(scale=1):
            image_input = gr.Image(
                label="Unggah Gambar Daun Cabai",
                type="pil",
                image_mode="RGB",
                sources=["upload", "clipboard"],
                height=360,
            )
            predict_button = gr.Button("Analisis Gambar", variant="primary")
            clear_button = gr.ClearButton(
                [image_input],
                value="Bersihkan",
            )

        with gr.Column(scale=1):
            disease_output = gr.Textbox(
                label="Label Penyakit",
                placeholder="Hasil prediksi akan tampil di sini.",
                interactive=False,
            )
            confidence_output = gr.Textbox(
                label="Confidence Score",
                placeholder="0.00%",
                interactive=False,
            )
            recommendation_output = gr.Textbox(
                label="Rekomendasi Langkah Penanganan",
                lines=8,
                placeholder="Rekomendasi akan tampil setelah gambar dianalisis.",
                interactive=False,
            )

    predict_button.click(
        fn=predict,
        inputs=image_input,
        outputs=[
            disease_output,
            confidence_output,
            recommendation_output,
            predicted_label_state,
        ],
    )

    image_input.change(
        fn=predict,
        inputs=image_input,
        outputs=[
            disease_output,
            confidence_output,
            recommendation_output,
            predicted_label_state,
        ],
    )

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Chatbot Konsultasi AgriScan")
            chatbot = gr.Chatbot(
                label="Tanya AgriScan",
                height=320,
            )
            chat_input = gr.Textbox(
                label="Pertanyaan",
                placeholder="Contoh: bagaimana cara mencegah penyakit ini menyebar?",
                lines=2,
            )
            with gr.Row():
                send_button = gr.Button("Kirim", variant="primary")
                clear_chat_button = gr.ClearButton(
                    [chatbot, chat_input],
                    value="Bersihkan Chat",
                )

    send_button.click(
        fn=chat_with_agriscan,
        inputs=[
            chat_input,
            chatbot,
            predicted_label_state,
            confidence_output,
        ],
        outputs=[chatbot, chat_input],
    )
    chat_input.submit(
        fn=chat_with_agriscan,
        inputs=[
            chat_input,
            chatbot,
            predicted_label_state,
            confidence_output,
        ],
        outputs=[chatbot, chat_input],
    )

    gr.Markdown(
        """
        **Catatan:** hasil prediksi adalah bantuan awal berbasis citra. Untuk keputusan
        pengendalian di lahan, tetap pertimbangkan gejala lapangan, umur tanaman,
        cuaca, dan konsultasi dengan ahli/penyuluh pertanian.
        """
    )


if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Soft(primary_hue="green", neutral_hue="slate"),
        css=CUSTOM_CSS,
    )
