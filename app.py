import os
import shutil
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
if "GOOGLE_API_KEY" in st.secrets:
    os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]

from src.chatbot import get_answer
from data.urls import URLS
from src.ingest import build_database

if not os.path.exists("./chroma_db") or not os.listdir("./chroma_db"):
    build_database()

# 1. Page configuration
st.set_page_config(page_title="Multi-Website AI Chatbot", page_icon="🤖", layout="centered")
st.title("🤖 Multi-Website AI Chatbot")
st.caption("Answers strictly from your curated Python, AI, and ML documentation.")

# 2. Sidebar showing indexed websites and clear chat button
with st.sidebar:
    st.header("🌐 Knowledge Sources")
    st.write("This chatbot only uses these websites:")
    for url in URLS:
        st.markdown(f"- [{url}]({url})")
    
    st.divider()
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

    if st.button("🔄 Rebuild Knowledge Base"):
        import chromadb
        chromadb.api.client.SharedSystemClient.clear_system_cache()
        if os.path.exists("./chroma_db"):
            shutil.rmtree("./chroma_db")
        with st.spinner("Scraping websites and rebuilding database..."):
            build_database()
        st.success("Database rebuilt!")
        st.rerun()


# 3. Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# 4. Display previous messages on screen
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message and message["sources"]:
            with st.expander("📚 View Sources"):
                for src in message["sources"]:
                    st.write(f"- {src}")

# 5. Chat input box at the bottom
if prompt := st.chat_input("Ask a question about your websites..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate and show assistant answer
    with st.chat_message("assistant"):
        with st.spinner("Searching your websites..."):
            answer, sources = get_answer(prompt)
            st.markdown(answer)
            if sources:
                with st.expander("📚 View Sources"):
                    for src in sources:
                        st.write(f"- {src}")

    # Save assistant response to history
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": list(sources)
    })
