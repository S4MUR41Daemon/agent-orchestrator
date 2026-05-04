import os

import replicate
import requests

from utils.secrets import get as get_secret


MODEL = "meta/musicgen:671ac645ce5e552cc63a54a2bbff63fcf798043399421d6d8962a4db0b08f2db"


def generate(prompt: str) -> bytes:
    token = get_secret("REPLICATE_API_TOKEN")
    if not token:
        raise EnvironmentError(
            "REPLICATE_API_TOKEN no está definido. Obtén un token en replicate.com "
            "y añádelo a .env o a Streamlit Secrets."
        )
    os.environ["REPLICATE_API_TOKEN"] = token

    output_url = replicate.run(MODEL, input={"prompt": prompt, "duration": 8})
    response = requests.get(str(output_url), timeout=120)
    response.raise_for_status()
    return response.content
