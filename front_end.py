import hashlib
import os
import uuid
from datetime import datetime, timedelta

import requests
import streamlit as st
from streamlit_cookies_controller import CookieController

cookie = CookieController()
chat_session_id = None
def generate_chat_session_id():
    return hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()

def get_chat_session_id():
    chat_session_id = cookie.get("chat_session_id")

    if chat_session_id is None:
        expiration_date = datetime.now() + timedelta(days=30)
        chat_session_id = generate_chat_session_id()
        cookie.set("chat_session_id", chat_session_id, expires=expiration_date, secure=True)

    return chat_session_id


def display_json_objects(json_objects):
    """Display a list of JSON objects in a structured format with expanders."""
    st.header("See the agents actions")

    for idx, json_obj in enumerate(json_objects):
        with st.expander(f"Agent {json_obj['name']}"):
            st.json(json_obj)  # Pretty print JSON

SIDEBAR_COLOR = "#ADD8E6"
TITLE_COLOR = "#ADD8E6"

CHATBOT_URL = os.getenv(
    "CHATBOT_URL", "http://localhost:8000/compare_lightrag/"
)

user_full_name = "Ryoma Ikku"

with st.sidebar:
    st.header("About")
    st.subheader("What this chatbot does")
    st.markdown("""
This chatbot answers questions about Formula 1 technical regulations,
with a specific focus on the 2025 and 2026 seasons.

It is designed to explain regulation details, highlight key technical changes,
and compare different rule sets using official FIA technical regulations
and related comparison articles as its knowledge base.

Rather than relying on general knowledge, the chatbot generates answers
by referencing these predefined documents, making it suitable for
technical analysis, learning, and regulation comparison.
""")

    st.subheader("Technology")
    st.markdown("""
The system is built using Large Language Models (LLMs) combined with
Retrieval-Augmented Generation (RAG).

Relevant information is first retrieved from stored documents using a retrieval system,
and then passed to the LLM to generate the final response.
This approach helps reduce hallucinations and improves the accuracy of answers.

The project also focuses on clean Python project structure and practical AI system design.
""")

    user_full_name = st.text_input('Enter your name', value='Ryoma Ikku')

    st.subheader("Example questions")
    st.markdown("""
    - What are the main technical differences between the 2025 and 2026 F1 regulations?
    - How do the 2026 regulations change aerodynamics compared to 2025?
    - What happens to the front wing regulations in 2026?
    - How do power unit rules differ between 2025 and 2026?
    - Which regulation changes have the biggest impact on car design?
    - Why were these regulation changes introduced for 2026?
    - Can you summarize the key points of the 2026 technical regulations?
    """)


st.markdown(
    f"<h1 style='text-align: center; color: {TITLE_COLOR};'>F1 Technical Regulations Chatbot</h1>",
    unsafe_allow_html=True
)

st.info(
    """Ask questions about Formula 1 2025 & 2026 technical regulations,
including key rule changes and technical comparisons."""
)


if "messages" not in st.session_state:
    st.session_state.messages = []

for idx, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        if "output" in message.keys():
            st.markdown(message["output"])

        if "explanation" in message.keys():
            if st.toggle("How was this generated", key=f"{idx}"):
                display_json_objects(message["explanation"])

if prompt := st.chat_input("What do you want to know?"):
    if chat_session_id is None:
        chat_session_id = get_chat_session_id()

    st.chat_message("user").markdown(prompt)

    st.session_state.messages.append({"role": "user", "output": prompt})

    data = {"text": prompt, "user_full_name": user_full_name, "session_id": chat_session_id}

    with st.spinner("Searching for an answer..."):
        response = requests.post(CHATBOT_URL, json=data)

        if response.status_code == 200:
            output_text = response.json()["output"]
            explanation = response.json()["intermediate_actions"]

        else:
            output_text = """An error occurred while processing your message.
            Please try again or rephrase your message."""
            explanation = output_text

    st.chat_message("assistant").markdown(output_text)

    if st.toggle("How was this generated"):
        display_json_objects(explanation)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "output": output_text,
            "explanation": explanation,
        }
    )
 