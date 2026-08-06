import os
import json
import time
from datetime import datetime

CHAT_DIR = "./chat_history"

def get_pdf_chat_dir(pdf_name: str) -> str:
    name = os.path.splitext(pdf_name)[0]
    path = os.path.join(CHAT_DIR, name)
    os.makedirs(path, exist_ok=True)
    return path

def create_new_chat(pdf_name: str) -> dict:
    chat_id= f"chat_{int(time.time())}"
    chat = {
        "id": chat_id,
        "title": "New Chat",
        "create_at": datetime.now().strftime("%b %d, %Y %I: %M %p"),
        "messages": []
    }
    save_chat(pdf_name, chat)
    return chat

def save_chat(pdf_name: str, chat: dict):
    chat_dir = get_pdf_chat_dir(pdf_name)
    path = os.path.join(chat_dir, f"{chat['id']}.json")
    with open(path, "w") as f:
        json.dump(chat, f, indent=2)

def load_chat(pdf_name: str, chat_id: str) -> dict:
    chat_dir = get_pdf_chat_dir(pdf_name)
    path = os.path.join(chat_dir, f"{chat_id}.json")
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return None

def get_all_chats(pdf_name: str) -> list:
    chat_dir = get_pdf_chat_dir(pdf_name)
    chats = []
    for filename in os.listdir(chat_dir):
        if filename.endswith(".json"):
            path = os.path.join(chat_dir, filename)
            with open(path, "r") as f:
                chat = json.load(f)
                chats.append(chat)

    chats.sort(key=lambda x: x["id"], reverse=True)
    return chats

def delete_chat(pdf_name:str, chat_id: str):
    chat_dir = get_pdf_chat_dir(pdf_name)
    path = os.path.join(chat_dir, f"{chat_id}.json")
    if os.path.exists(path):
        os.remove(path)

def generate_title(first_message: str) -> str:
    title = first_message.strip()
    if len(title)>40:
        title = title[:40] + "..."
    return title

