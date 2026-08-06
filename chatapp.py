import streamlit as st
import os
import re
import shutil
from rag import load_qa_chain, smart_answer
from ingest import ingest
from chat_store import (
    create_new_chat, save_chat, load_chat,
    get_all_chats, delete_chat, generate_title,
    get_pdf_chat_dir
)

DOCS_DIR = "./docs"
VS_DIR = "./vectorstores"
os.makedirs(DOCS_DIR, exist_ok=True)
os.makedirs(VS_DIR, exist_ok=True)

def get_vectorstore_path(pdf_name: str) -> str:
    name = os.path.splitext(pdf_name)[0]
    return os.path.join(VS_DIR, name)

def get_indexed_pdfs() -> list:
    if not os.path.exists(DOCS_DIR):
        return []
    return [f for f in os.listdir(DOCS_DIR)
            if f.endswith(".pdf") and
            os.path.exists(get_vectorstore_path(f))]

@st.cache_resource
def get_chain(pdf_name: str):
    return load_qa_chain(get_vectorstore_path(pdf_name))

# ── Session state defaults ────────────────────────────────
if "active_pdf" not in st.session_state:
    st.session_state.active_pdf = None
if "active_chat_id" not in st.session_state:
    st.session_state.active_chat_id = None
if "current_messages" not in st.session_state:
    st.session_state.current_messages = []

# ── Sidebar ───────────────────────────────────────────────
with st.sidebar:
    st.header("📚 RAG Chatbot")

    # upload section
    with st.expander("➕ Upload PDF", expanded=False):
        uploaded_file = st.file_uploader(
            "Drop PDF here",
            type="pdf",
            label_visibility="collapsed"
        )
        if uploaded_file:
            if st.button("Process", use_container_width=True):
                file_path = os.path.join(DOCS_DIR, uploaded_file.name)
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                vs_path = get_vectorstore_path(uploaded_file.name)
                with st.spinner(f"Indexing..."):
                    ingest(file_path, vs_path)
                st.success("✅ Ready!")
                st.rerun()

    st.divider()

    # document list
    pdfs = get_indexed_pdfs()
    if not pdfs:
        st.caption("No documents yet. Upload one above!")
    else:
        for pdf in pdfs:
            # document header
            with st.expander(f"📄 {pdf}", expanded=(st.session_state.active_pdf == pdf)):

                # new chat button
                if st.button("✏️ New Chat", key=f"new_{pdf}", use_container_width=True):
                    new_chat = create_new_chat(pdf)
                    st.session_state.active_pdf = pdf
                    st.session_state.active_chat_id = new_chat["id"]
                    st.session_state.current_messages = []
                    st.rerun()      

                # list all chats for this pdf
                chats = get_all_chats(pdf)
                if chats:
                    for chat in chats:
                        is_active = (
                                st.session_state.active_chat_id == chat["id"] and
                                st.session_state.active_pdf == pdf
                        )
                        col1, col2 = st.columns([5, 1])
                        with col1:
                            label = f"{'→ ' if is_active else ''}{chat['title']}"
                            if st.button(
                                    label,
                                    key=f"chat_{pdf}_{chat['id']}",
                                    use_container_width=True
                            ):
                                st.session_state.active_pdf = pdf
                                st.session_state.active_chat_id = chat["id"]
                                st.session_state.current_messages = chat["messages"]
                                st.rerun()
                        with col2:
                            if st.button("🗑️", key=f"del_{pdf}_{chat['id']}"):
                                delete_chat(pdf, chat["id"])
                                if st.session_state.active_chat_id == chat["id"]:
                                    st.session_state.active_chat_id = None
                                    st.session_state.current_messages = []
                                st.rerun()
                else:
                    st.caption("No chats yet")

                st.divider()

                # delete document
                if st.button(
                        f"🗑️ Delete document",
                        key=f"deldoc_{pdf}",
                        use_container_width=True
                ):
                    os.remove(os.path.join(DOCS_DIR, pdf))
                    vs_path = get_vectorstore_path(pdf)
                    if os.path.exists(vs_path):
                        shutil.rmtree(vs_path)
                    chat_dir = get_pdf_chat_dir(pdf)
                    if os.path.exists(chat_dir):
                        shutil.rmtree(chat_dir)
                    if st.session_state.active_pdf == pdf:
                        st.session_state.active_pdf = None
                        st.session_state.active_chat_id = None
                        st.session_state.current_messages = []
                    st.rerun()

# ── Main area ─────────────────────────────────────────────
if not st.session_state.active_pdf or not st.session_state.active_chat_id:
    st.title("RAG Chatbot 🤖")
    st.info("👈 Select a document and start a new chat from the sidebar!")

else:
    active_pdf = st.session_state.active_pdf
    active_chat_id = st.session_state.active_chat_id

    # always load fresh from disk
    chat = load_chat(active_pdf, active_chat_id)

    # if chat file doesn't exist reset state
    if not chat:
        st.session_state.active_chat_id = None
        st.session_state.current_messages = []
        st.rerun()

    st.session_state.current_messages = chat["messages"]
    st.title(f"💬 {active_pdf}")
    st.caption(f"Chat: {chat.get('title', 'New Chat')} · {chat.get('created_at', '')}")

    chain = get_chain(active_pdf)

    # render messages
    for message in st.session_state.current_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # chat input
    if prompt := st.chat_input(f"Ask about {active_pdf}..."):
        # add user message
        st.session_state.current_messages.append(
            {"role": "user", "content": prompt}
        )
        with st.chat_message("user"):
            st.markdown(prompt)

        # generate answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = smart_answer(
                    vectorstore_path=get_vectorstore_path(active_pdf),
                    question=prompt,
                    chat_history=st.session_state.current_messages
                )
            st.markdown(answer)

        # add assistant message
        st.session_state.current_messages.append(
            {"role": "assistant", "content": answer}
        )

        # save to disk
        chat = load_chat(active_pdf, active_chat_id)
        if chat:
            chat["messages"] = st.session_state.current_messages
            # auto title from first question
            if chat["title"] == "New Chat" and len(st.session_state.current_messages) >= 1:
                chat["title"] = generate_title(prompt)
            save_chat(active_pdf, chat)

        st.rerun()