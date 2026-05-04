"""
Cliente centralizado para NVIDIA NIM API.

Por qué existe este módulo:
- NIM es OpenAI-compatible pero apunta a build.nvidia.com, no a api.openai.com.
- Centralizar la creación del cliente evita repetir la URL base y la lógica
  de reintentos en cada agente.
- Todos los agentes importan `chat()` en lugar de instanciar OpenAI() cada uno.
"""

import time
from typing import Optional

from openai import OpenAI, APITimeoutError, RateLimitError, APIStatusError

from utils.secrets import get as get_secret

# ── Modelos disponibles en NIM ────────────────────────────────────────────────
# Cada constante documenta el modelo que usa cada agente.
# Cambiar aquí afecta a todo el sistema sin tocar los agentes.
MODEL_REASONING = "moonshotai/kimi-k2-instruct"      # orquestador + revisor
MODEL_CODE = "moonshotai/kimi-k2-instruct"           # analista + coder
MODEL_TEXT = "meta/llama-4-maverick-17b-128e-instruct"  # redactor

# ── Cliente singleton ─────────────────────────────────────────────────────────
# Creamos un solo cliente por proceso. OpenAI() es thread-safe y reutilizable.
def _build_client() -> OpenAI:
    api_key = get_secret("NVIDIA_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "NVIDIA_API_KEY no está definida. "
            "Añádela a .env o a Streamlit Secrets."
        )
    return OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=api_key,
    )

_client: Optional[OpenAI] = None

def get_client() -> OpenAI:
    """Devuelve el cliente NIM, creándolo en el primer uso (lazy singleton)."""
    global _client
    if _client is None:
        _client = _build_client()
    return _client


# ── Función principal de llamada ──────────────────────────────────────────────
def chat(
    model: str,
    messages: list[dict],
    max_tokens: int = 2048,
    temperature: float = 0.6,
    retries: int = 3,
) -> str:
    """
    Llama al modelo NIM y devuelve el texto de respuesta.

    Por qué reintentos aquí y no en los agentes:
    - Los errores de red/rate-limit son infraestructura, no lógica de agente.
    - Centralizar backoff exponencial evita duplicarlo en 4 agentes distintos.

    Args:
        model: ID del modelo NIM (usa las constantes MODEL_* de arriba).
        messages: Historial en formato OpenAI [{"role": ..., "content": ...}].
        max_tokens: Límite de tokens en la respuesta.
        temperature: Creatividad (0 = determinista, 1 = creativo).
        retries: Número de reintentos ante errores transitorios.

    Returns:
        Texto de la respuesta del modelo.

    Raises:
        APIStatusError: Si el error no es transitorio (ej. 401 Unauthorized).
        RuntimeError: Si se agotan todos los reintentos.
    """
    client = get_client()
    delay = 2.0  # segundos de espera inicial para backoff exponencial

    for attempt in range(1, retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return response.choices[0].message.content or ""

        except RateLimitError:
            # NIM devuelve 429 cuando se supera el límite de la free tier.
            # Esperamos y reintentamos con backoff exponencial.
            if attempt == retries:
                raise RuntimeError(f"Rate limit superado tras {retries} intentos.")
            print(f"[NIM] Rate limit — esperando {delay:.0f}s (intento {attempt}/{retries})")
            time.sleep(delay)
            delay *= 2

        except APITimeoutError:
            if attempt == retries:
                raise RuntimeError(f"Timeout tras {retries} intentos.")
            print(f"[NIM] Timeout — reintentando ({attempt}/{retries})")
            time.sleep(delay)
            delay *= 2

        except APIStatusError as e:
            # Errores 4xx no transitorios (401, 403, 404): no tiene sentido reintentar.
            raise
