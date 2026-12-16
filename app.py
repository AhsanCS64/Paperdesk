"""Paperdesk • a session-scoped research assistant for PDF documents."""
import base64
import hashlib
import html
import os
from pathlib import Path

import requests
import streamlit as st

from answers import DEFAULT_MODEL, generate
from search import Encoder, Library, UploadError, excerpts, extract, MAX_FILES, MAX_MB

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "sample" / "LoRA field guide.pdf"
st.set_page_config(page_title="Paperdesk · PDF research", page_icon=":material/book_2:",
                   layout="centered", initial_sidebar_state="expanded", menu_items={})
st.html(ROOT / "style.css")
state = st.session_state


@st.cache_resource(show_spinner=False)
def load_model():
    return Encoder()


def secret(key, default=""):
    value = os.environ.get(key)
    if value is None:
        try:
            value = st.secrets.get(key, default)
        except FileNotFoundError:
            value = default
    return str(value).strip()


def clear_chat():
    state.turns = []


def download_text():
    parts = ["Paperdesk  /  Reading notes"]
    for turn in state.turns:
        parts.extend([turn["question"], turn["answer"], turn["mode"]])
        for i, p in enumerate(turn["sources"], 1):
            parts.append(f"[{i}] {p.name} · page {p.page}\n{p.text}")
    return "\n\n".join(parts)


def show_turn(turn):
    # Uploaded text and model output are displayed as escaped text, never as markup.
    st.html('<div class="question">' + html.escape(turn["question"]) + '</div>')
    st.html('<div class="response-label"><span>✳</span> ' + turn["mode"] + '</div>')
    if turn.get("warning"):
        st.caption(turn["warning"])
    st.html('<div class="answer">' + html.escape(turn["answer"]) + '</div>')
    sources = turn["sources"]
    if sources:
        with st.expander(f"View sources ({len(sources)})", icon=":material/format_quote:"):
            for index, p in enumerate(sources, 1):
                st.html(f'<div class="ref">[{index}] &nbsp;{html.escape(p.name)} · Page {p.page}</div>'
                        f'<div class="quote">{html.escape(p.text)}</div>')


account = secret("CLOUDFLARE_ACCOUNT_ID")
token = secret("CLOUDFLARE_API_TOKEN")
model = secret("CLOUDFLARE_MODEL", DEFAULT_MODEL)
configured = bool(account and token)
state.setdefault("turns", [])

with st.sidebar:
    st.html('<div class="identity"><span class="brandmark">P</span>Paperdesk</div>')
    st.html('<div class="label">LIBRARY</div>')
    files = st.file_uploader("Add PDFs", type=["pdf"], accept_multiple_files=True,
                             max_upload_size=MAX_MB, label_visibility="collapsed", key="pdfs")
    st.caption("Up to 5 PDFs · 10 MB each · 100 pages total")
    if len(files) > MAX_FILES:
        state.pop("workspace", None)
        clear_chat()
        st.error("Remove extra files to continue.")
        st.stop()
    demo = not files
    batch = [(SAMPLE.name, SAMPLE.read_bytes())] if demo else [(f.name, f.getvalue()) for f in files]
    signature = tuple((name, hashlib.sha256(data).digest()) for name, data in batch)
    if "workspace" not in state or state.workspace["id"] != signature:
        state.pop("workspace", None)
        clear_chat()
        try:
            passages, pages, skipped = extract(batch)
        except UploadError as exc:
            st.error(str(exc))
            st.stop()
        state.workspace = {"id": signature, "passages": passages, "pages": pages, "skipped": skipped}
    space = state.workspace
    names = list(dict.fromkeys(p.name for p in space["passages"]))
    if demo:
        st.html('<div class="sample"><small>SAMPLE DOCUMENT</small><br>LoRA field guide.pdf</div>')
        st.download_button("Read sample PDF", batch[0][1], file_name=SAMPLE.name, mime="application/pdf",
                           icon=":material/download:", type="tertiary", on_click="ignore")
    if space["skipped"]:
        st.caption(f'{space["skipped"]} pages had no readable text and were skipped.')
    st.divider()
    st.html('<div class="label">ANSWER MODE</div>')
    ai = st.toggle("Cloudflare AI", value=False, disabled=not configured,
                   help="When enabled, Cloudflare receives excerpts, filenames, the question and recent chat. "
                        "The app owner can enable this option by adding Cloudflare credentials.")
    if ai:
        st.caption("Questions, recent chat and relevant excerpts go to Cloudflare. Check the cited pages.")
    elif configured:
        st.caption("Showing direct quotes. Switch on AI for generated answers.")
    else:
        st.caption("Showing direct quotes with page references. No text is sent to an AI service.")
    if "library" in space and space["library"].index is None:
        st.warning("MiniLM is unavailable. Using keyword search.")
        if st.button("Retry semantic search"):
            del space["library"]
            st.rerun()
    if state.turns:
        st.download_button("Save reading notes", download_text(), file_name="Paperdesk notes.txt",
                           mime="text/plain", icon=":material/download:", width="stretch", on_click="ignore")
    with st.expander("About your files", icon=":material/lock:"):
        st.caption("The Streamlit server reads PDFs for this session. Changing the selection clears the chat. "
                   "Remove every upload to return to the sample. Use only files you have permission to process.")

with st.container(horizontal=True, vertical_alignment="center", key="topline"):
    count = len(names)
    label = "Sample" if demo else f"{count} PDF" + ("s" if count > 1 else "")
    pages_label = f'{space["pages"]} page' + ("s" if space["pages"] != 1 else "")
    st.html(f'<div class="status"><i></i>{label} &nbsp; / &nbsp; {pages_label}</div>')
    st.button("New chat", on_click=clear_chat, disabled=not state.turns, icon=":material/add:", type="tertiary")

suggestion = None
if not state.turns:
    art = base64.b64encode((ROOT / "book.svg").read_bytes()).decode("ascii")
    st.html(f'<img class="book" alt="Open book" src="data:image/svg+xml;base64,{art}">')
    subtitle = ("Try a question about the LoRA guide or upload your own PDFs."
                if demo else "Ask about a detail or compare documents. Open the sources to check each passage.")
    st.html(f'<div class="intro"><h1>Ask your documents</h1><p>{subtitle}</p></div>')
    prompts = (["How does LoRA adapt a model?", "What does rank control?", "Why does LoRA use less training memory?"]
               if demo else ["Give me an overview", "What are the key findings?",
                             "Compare the main ideas across the files" if count > 1 else "What limitations are mentioned?"])
    with st.container(key="prompts", gap="small"):
        for n, prompt in enumerate(prompts):
            if st.button(prompt, key=f"prompt{n}", icon=":material/north_east:", icon_position="right",
                         width="stretch"):
                suggestion = prompt
else:
    for turn in state.turns:
        show_turn(turn)

typed = st.chat_input("Ask a question about your PDFs…", max_chars=800)
question = (typed or suggestion or "").strip()
if question:
    warning = ""
    if "library" not in space:
        with st.spinner("Building your search index. The first run downloads a 23 MB model…"):
            try:
                space["library"] = Library(space["passages"], load_model())
            except Exception:
                space["library"] = Library(space["passages"], None)
    with st.spinner("Checking the source pages…"):
        sources = space["library"].find(question, state.turns)
        answer = excerpts(question, sources, space["library"].encoder, state.turns)
        mode = "Source excerpts" if sources else "Search results"
        if ai and sources:
            try:
                answer = generate(account, token, model, question, state.turns, sources)
                mode = "Cloudflare AI"
            except (requests.RequestException, ValueError):
                warning = "AI could not return a cited answer. Showing the original text instead."
        state.turns.append(dict(question=question, answer=answer, mode=mode, sources=sources, warning=warning))
        state.turns = state.turns[-30:]
    st.rerun()
