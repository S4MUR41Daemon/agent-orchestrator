from typing import Any

import streamlit as st

from agents.orchestrator import run as run_orchestrator
from utils import image_client, music_client
from utils.nim_client import MODEL_TEXT, chat


SYSTEM_PROMPT_TEXT = "Eres un escritor técnico experto. Responde en Markdown."
MODES = ("Código", "Texto", "Imágenes", "Música")


def get_history(mode: str) -> list[dict[str, Any]]:
    key = f"history_{mode}"
    if key not in st.session_state:
        st.session_state[key] = []
    return st.session_state[key]


def extract_reviewer_message(context: list[dict[str, Any]]) -> str:
    for message in reversed(context):
        content = str(message.get("content", ""))
        if "[REVISOR]" in content:
            return content.split("[REVISOR]", 1)[1].strip()
    return "No se encontró una respuesta del revisor."


def build_text_messages(history: list[dict[str, Any]]) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT_TEXT}]
    messages.extend(
        {"role": message["role"], "content": str(message["content"])}
        for message in history
        if message.get("role") in {"user", "assistant"}
    )
    return messages


def render_history(history: list[dict[str, Any]], mode: str) -> None:
    for message in history:
        with st.chat_message(message["role"]):
            if mode == "Imágenes" and message["role"] == "assistant":
                st.image(message["content"])
            elif mode == "Música" and message["role"] == "assistant":
                st.audio(message["content"], format="audio/wav")
            else:
                st.markdown(str(message["content"]))


def handle_prompt(mode: str, prompt: str, history: list[dict[str, Any]]) -> None:
    history.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Procesando..."):
            if mode == "Código":
                context = run_orchestrator(prompt, [])
                response = extract_reviewer_message(context)
                history.append({"role": "assistant", "content": response})
                st.markdown(response)
            elif mode == "Texto":
                response = chat(
                    MODEL_TEXT,
                    build_text_messages(history),
                    max_tokens=1024,
                    temperature=0.7,
                )
                history.append({"role": "assistant", "content": response})
                st.markdown(response)
            elif mode == "Imágenes":
                uploaded = st.session_state.get("uploaded_image")
                if uploaded is not None:
                    image = image_client.edit(uploaded, prompt)
                else:
                    image = image_client.generate(prompt)
                history.append({"role": "assistant", "content": image})
                st.image(image)
            elif mode == "Música":
                audio = music_client.generate(prompt)
                history.append({"role": "assistant", "content": audio})
                st.audio(audio, format="audio/wav")


st.set_page_config(page_title="Multi Chat IA")
st.title("Multi Chat IA")

mode = st.sidebar.radio("Modo", MODES)
history = get_history(mode)

if mode == "Imágenes":
    uploaded_file = st.file_uploader(
        "Sube una imagen para editar (opcional)",
        type=["png", "jpg", "jpeg"],
        key="image_upload",
    )
    st.session_state["uploaded_image"] = uploaded_file.read() if uploaded_file else None
    if uploaded_file:
        st.image(uploaded_file, caption="Imagen original", use_container_width=True)

render_history(history, mode)

if prompt := st.chat_input("Escribe tu prompt..."):
    handle_prompt(mode, prompt, history)
