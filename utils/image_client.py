import base64
import io

import requests

from utils.secrets import get as get_secret


URL = "https://ai.api.nvidia.com/v1/genai/stabilityai/stable-diffusion-xl"


def _headers() -> dict:
    api_key = get_secret("NVIDIA_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "NVIDIA_API_KEY no está definida. Añádela a .env o a Streamlit Secrets."
        )
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }


def generate(prompt: str) -> io.BytesIO:
    body = {
        "text_prompts": [{"text": prompt}],
        "seed": 0,
        "sampler": "K_EULER_ANCESTRAL",
        "steps": 25,
    }
    response = requests.post(URL, headers=_headers(), json=body, timeout=120)
    response.raise_for_status()
    return io.BytesIO(base64.b64decode(response.json()["artifacts"][0]["base64"]))


def edit(image_bytes: bytes, prompt: str, strength: float = 0.6) -> io.BytesIO:
    init_image = base64.b64encode(image_bytes).decode("utf-8")
    body = {
        "text_prompts": [{"text": prompt}],
        "init_image": init_image,
        "strength": strength,
        "seed": 0,
        "sampler": "K_EULER_ANCESTRAL",
        "steps": 25,
    }
    response = requests.post(URL, headers=_headers(), json=body, timeout=120)
    response.raise_for_status()
    return io.BytesIO(base64.b64decode(response.json()["artifacts"][0]["base64"]))
