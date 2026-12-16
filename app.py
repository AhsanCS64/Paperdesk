"""Paperdesk • a session-scoped research assistant for PDF documents."""
import hashlib
import html
import os
import re
from pathlib import Path

import requests
import streamlit as st

from answers import DEFAULT_MODEL, generate
from search import Encoder, Library, UploadError, excerpts, extract, MAX_FILES, MAX_MB, MAX_PAGES

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "sample" / "LoRA field guide.pdf"
LOGO = ROOT / "paperdesk-logo.png"
LANDSCAPE = ROOT / "reading-landscape.png"
st.set_page_config(page_title="Paperdesk · PDF research", page_icon=LOGO,
                   layout="wide", initial_sidebar_state="auto", menu_items={})
st.html(ROOT / "style.css")
state = st.session_state


@st.cache_resource(show_spinner=False)
def load_model():
    return Encoder()


def secret(key, default=""):
    value = os.environ.get(key)
    if not value:
        try:
            value = st.secrets.get(key, default)
        except FileNotFoundError:
            value = default
    return str(value).strip()


def clear_chat():
    state.turns = []
    state.view = "Chat"


def set_documents(files):
    """Validate the entire replacement before releasing the current library."""
    demo = not files
    batch = files or [(SAMPLE.name, SAMPLE.read_bytes())]
    unique = {}
    for name, data in batch:
        unique.setdefault(hashlib.sha256(data).digest(), (name, data))
    if len(unique) > MAX_FILES:
        raise UploadError(f"Keep up to {MAX_FILES} PDFs in the library.")
    signature = (demo, tuple((name, digest) for digest, (name, _) in unique.items()))
    if state.get("workspace", {}).get("id") == signature:
        return False
    documents = {}
    passages, pages, skipped = extract(unique.values(), page_text=documents)
    state.workspace = {
        "id": signature, "demo": demo, "documents": documents,
        "files": {name: data for name, (_, data) in zip(documents, unique.values())},
        "pages": pages, "passages": passages, "skipped": skipped,
    }
    state.saved = {}
    clear_chat()
    return True


def page_count(n):
    return f"{n} page" if n == 1 else f"{n} pages"


def download_text(turns):
    parts = ["Paperdesk  /  Reading notes"]
    for turn in turns:
        parts.extend([turn["question"], turn["answer"], turn["mode"]])
        for i, p in enumerate(turn["sources"], 1):
            parts.append(f"[{i}] {p.name} · page {p.page}\n{p.text}")
    return "\n\n".join(parts)


def export_notes(turns):
    st.download_button("Download notes", download_text(turns), file_name="Paperdesk notes.txt",
                       mime="text/plain", icon=":material/download:", on_click="ignore",
                       key="export", type="tertiary")


def change_notice():
    if state.turns or state.saved:
        st.warning("Changing documents clears this chat and saved answers.")
        notes = {turn["id"]: turn for turn in state.turns}
        notes.update(state.saved)
        st.download_button("Download all notes", download_text(notes.values()), file_name="Paperdesk notes.txt",
                           mime="text/plain", icon=":material/download:", key="backup", on_click="ignore")


@st.dialog("Document library", icon=":material/upload_file:")
def upload_dialog():
    st.caption(f"Up to {MAX_FILES} PDFs · {MAX_MB} MB each · {MAX_PAGES} pages in total")
    current = {} if space["demo"] else space["files"]
    if current:
        keep = st.multiselect("Keep in library", list(current), default=list(current))
    else:
        keep = []
    uploads = st.file_uploader("Choose PDFs with selectable text", type=["pdf"],
                               accept_multiple_files=True, max_upload_size=MAX_MB)
    if space["demo"]:
        st.caption("Your PDFs will replace the sample guide.")
    change_notice()
    changed = bool(uploads) or len(keep) != len(current)
    label = "Update library" if current else "Add to library"
    if current and not keep and not uploads:
        label = "Return to sample"
    if st.button(label, type="primary", width="stretch", disabled=not changed):
        files = [(name, current[name]) for name in keep]
        files.extend((f.name, f.getvalue()) for f in uploads)
        try:
            with st.spinner("Reading your PDFs…"):
                if set_documents(files):
                    st.rerun()
                st.info("These files are already in your library.")
        except UploadError as exc:
            st.error(str(exc))


def highlight(text, passage, quotes):
    """Highlight verbatim answer text, falling back to the retrieved passage."""
    matches = [quote for quote in quotes if quote and quote in passage]
    if not matches and passage:
        matches = [passage]
    if not matches:
        return html.escape(text)
    pattern = "|".join(re.escape(quote) for quote in matches)
    pieces = re.split(f"({pattern})", text)
    return "".join(f"<mark>{html.escape(piece)}</mark>" if i % 2 else html.escape(piece)
                   for i, piece in enumerate(pieces))


@st.dialog("Page reader", width="large", icon=":material/menu_book:")
def reader(name, page=1, passage="", quotes=()):
    documents = space["documents"]
    origin = name
    if len(documents) > 1:
        name = st.selectbox("Document", list(documents), index=list(documents).index(name))
    else:
        st.html(f'<div class="reader-name">{html.escape(name)}</div>')
    pages = documents[name]
    with st.container(horizontal=True, vertical_alignment="center", key="page-tools"):
        number = st.selectbox("Page", range(1, len(pages) + 1), index=min(page, len(pages)) - 1,
                              format_func=lambda n: f"Page {n} of {len(pages)}",
                              label_visibility="collapsed", width=160)
        st.download_button("Download PDF", space["files"][name], file_name=name, mime="application/pdf",
                           icon=":material/download:", type="tertiary", on_click="ignore")
    text = pages[number - 1]
    if text:
        content = highlight(text, passage, quotes) if name == origin and number == page else html.escape(text)
        st.html(f'<article class="reader-text">{content}</article>')
    else:
        st.info("This page has no selectable text. Download the PDF to see the original.")
    st.caption("Extracted text · Download the PDF for the original layout and figures.")


def show_sidebar():
    with st.container(horizontal=True, vertical_alignment="center", key="brand", gap=None):
        st.image(LOGO, width=44, alt="")
        st.html('<div class="identity">Paperdesk</div>')
    action = None
    if st.button("Add PDFs", icon=":material/add:", key="upload", type="primary", width="stretch"):
        action = ("upload",)
    st.html(f'<div class="library-heading">Library <span>{len(names)}</span></div>')
    with st.container(key="library", gap="small"):
        for i, name in enumerate(names):
            meta = page_count(len(space["documents"][name]))
            if space["demo"]:
                meta += "  ·  Sample"
            with st.container(key=f"doc-{i}", horizontal=True, vertical_alignment="center",
                              wrap=False, gap=None):
                st.html('<span class="file-icon" aria-hidden="true">PDF</span>', width="content")
                st.html(f'<div class="filename" title="{html.escape(name)}">{html.escape(name)}</div>'
                        f'<div class="metadata">{meta}</div>')
                if st.button(f"Open document {i + 1}", key=f"open-{i}", icon=":material/visibility:", type="tertiary"):
                    action = ("read", name)
    if not space["demo"] and st.button("Manage PDFs", key="manage", icon=":material/tune:", type="tertiary"):
        action = ("upload",)
    if space["skipped"]:
        st.caption(f'{page_count(space["skipped"])} skipped due to missing text.')
    st.divider()
    st.html('<div class="side-heading">Answer mode</div>')
    with st.container(key="mode", gap="xsmall"):
        st.toggle("Cloudflare AI", disabled=not configured, key="cloud_ai", width="stretch",
                  help="Generate answers from relevant passages. The app owner must configure a Cloudflare account ID and token.")
        if configured and state.cloud_ai:
            st.caption("Cloudflare receives your question, recent chat, filenames and relevant passages.")
        elif configured:
            st.caption("Showing direct quotes. Turn on AI for a summary with citations.")
        else:
            st.caption("Direct quotes with page references. AI requires Cloudflare credentials.")
    if "library" in space and space["library"].index is None:
        st.warning("Using keyword search while MiniLM is unavailable.")
        if st.button("Retry semantic search"):
            del space["library"]
            st.rerun()
    with st.container(key="privacy"):
        with st.expander("Files & privacy", icon=":material/shield_lock:", type="compact"):
            st.caption("This session holds your files, saved answers and last 30 questions. "
                       "New chat keeps your PDFs and saved answers. Changing files clears both chat and saves. "
                       "Remove all uploads to return to the sample.")
            st.caption("The Streamlit server processes your PDFs. With AI off, search and answers stay on that server.")
    return action


def navigate(view):
    state.view = view


def toolbar():
    with st.container(horizontal=True, vertical_alignment="center", key="toolbar", wrap=False):
        with st.container(horizontal=True, key="views", wrap=False, gap=None):
            st.image(LOGO, width=32, alt="Paperdesk")
            for label, icon in (("Chat", "chat_bubble"), ("Saved", "bookmark")):
                title = f"Saved ({len(state.saved)})" if label == "Saved" and state.saved else label
                st.button(title, icon=f":material/{icon}:", type="tertiary", key="active" if state.view == label else "inactive",
                          on_click=navigate, args=(label,))
        st.button("New chat", on_click=clear_chat, disabled=not state.turns and state.view == "Chat",
                  icon=":material/add:", key="new")


def toggle_save(turn):
    if turn["id"] in state.saved:
        del state.saved[turn["id"]]
    else:
        state.saved[turn["id"]] = turn


def render_answer(turn):
    # Only citation numbers get markup. Treat PDF text and model output as untrusted.
    answer = html.escape(turn["answer"])

    def citation(match):
        if len(match[1]) <= 2 and 1 <= int(match[1]) <= len(turn["sources"]):
            return f'<sup class="citation">{match[1]}</sup>'
        return match[0]

    return re.sub(r"\[([0-9]+)\]", citation, answer)


def show_turn(turn):
    tid = turn["id"]
    saved = tid in state.saved
    with st.container(key=f"turn-{tid}", gap="small"):
        st.html('<div class="question">' + html.escape(turn["question"]) + '</div>')
        with st.container(horizontal=True, vertical_alignment="center", key=f"reply-{tid}", wrap=False):
            st.html(f'<div class="response-label"><span>✦</span> {turn["mode"]}</div>')
            st.button("Saved" if saved else "Save", key=f"save-{tid}", type="tertiary",
                      icon=":material/bookmark_added:" if saved else ":material/bookmark_add:",
                      on_click=toggle_save, args=(turn,), help="Remove from saved" if saved else "Save this answer")
        if turn.get("warning"):
            st.caption(turn["warning"])
        st.html(f'<div class="answer">{render_answer(turn)}</div>')
        sources = turn["sources"]
        if sources:
            with st.expander(f"View sources ({len(sources)})", icon=":material/format_quote:", key=f"sources-{tid}"):
                for index, p in enumerate(sources, 1):
                    with st.container(horizontal=True, vertical_alignment="center", wrap=False):
                        st.html(f'<div class="ref"><b>{index}</b> {html.escape(p.name)}</div>')
                        if st.button(f"Page {p.page}", key=f"source-{tid}-{index}", type="tertiary",
                                     icon=":material/open_in_new:", icon_position="right"):
                            quotes = re.findall(rf"“([^”]+)” \[{index}\]", turn["answer"])
                            reader(p.name, p.page, p.text, quotes)
                    st.html(f'<div class="quote">{html.escape(p.text)}</div>')


def composer(placeholder):
    with st.container(key="composer", gap=None):
        typed = st.chat_input(placeholder, max_chars=800, key="question")
        with st.container(key="context", horizontal=True, vertical_alignment="center", gap=None, wrap=False):
            if st.button("Add PDFs", type="tertiary", icon=":material/attach_file:", key="attach", help="Add PDFs"):
                upload_dialog()
            summary = f'{len(names)} PDF{"s" if len(names) != 1 else ""} · {page_count(space["pages"])}'
            if st.button(summary, type="tertiary", icon=":material/menu_book:", key="read", help="Open page reader"):
                reader(names[0])
    return typed


def welcome():
    with st.container(key="welcome", gap=None, horizontal_alignment="center"):
        st.image(LANDSCAPE, width=960, alt="")
        subtitle = ("Explore the sample LoRA guide or add your own PDFs."
                    if space["demo"] else "Ask a question and follow the citations back to the page.")
        st.html(f'<div class="intro"><h1>Ask your <em>documents</em></h1><p>{subtitle}</p></div>')
    question = composer("Ask a question about your PDFs…")
    if space["demo"]:
        prompts = [("auto_stories", "How does LoRA adapt a model?"),
                   ("tune", "What does rank control?"),
                   ("memory", "Why does LoRA use less training memory?")]
    else:
        prompts = [("subject", "Give me an overview"), ("lightbulb", "What are the key findings?"),
                   ("compare_arrows", "Compare the main ideas across the files") if len(names) > 1
                   else ("search", "What limitations are mentioned?")]
    with st.container(key="suggestions", horizontal=True, gap="small"):
        for n, (icon, prompt) in enumerate(prompts):
            if st.button(prompt, key=f"prompt{n}", icon=f":material/{icon}:", width="stretch", wrap=True):
                question = prompt
    return question


def ask(question):
    warning = ""
    if "library" not in space:
        with st.spinner("Preparing search and loading the embedding model…"):
            try:
                space["library"] = Library(space["passages"], load_model())
            except Exception:
                space["library"] = Library(space["passages"], None)
    with st.spinner("Checking the source pages…"):
        sources = space["library"].find(question, state.turns)
        answer = excerpts(question, sources, space["library"].encoder, state.turns)
        mode = "Source excerpts" if sources else "Search results"
    if ai and sources:
        with st.spinner("Writing a cited answer…"):
            try:
                answer = generate(account, token, model, question, state.turns, sources)
                mode = "Cloudflare AI"
            except (requests.RequestException, ValueError):
                warning = "AI could not return a cited answer. Showing the original text instead."
    state.turn_id += 1
    state.turns.append(dict(id=state.turn_id, question=question, answer=answer, mode=mode,
                            sources=sources, warning=warning))
    state.turns = state.turns[-30:]
    st.rerun()


account = secret("CLOUDFLARE_ACCOUNT_ID")
token = secret("CLOUDFLARE_API_TOKEN")
model = secret("CLOUDFLARE_MODEL", DEFAULT_MODEL)
configured = bool(account and token)
state.setdefault("turn_id", 0)
if "workspace" not in state or "documents" not in state.workspace:
    set_documents([])
space = state.workspace
names = list(space["documents"])

with st.sidebar:
    action = show_sidebar()
ai = configured and state.get("cloud_ai", False)
if action:
    if action[0] == "read":
        reader(action[1])
    else:
        upload_dialog()

toolbar()
question = None
with st.container(key="desk", gap="medium"):
    if state.view == "Saved":
        with st.container(horizontal=True, vertical_alignment="center", key="saved-title"):
            st.html('<h1 class="section-title">Saved answers</h1>')
            if state.saved:
                export_notes(state.saved.values())
        if not state.saved:
            with st.container(horizontal_alignment="center", key="empty"):
                st.image(LOGO, width=70, alt="")
                st.html('<div class="empty-saves"><h2>Keep a passage handy</h2>'
                        '<p>Select Save next to an answer to keep it here for this set of PDFs.</p></div>')
                st.button("Back to chat", key="back", on_click=navigate, args=("Chat",), icon=":material/arrow_back:")
        for turn in reversed(state.saved.values()):
            show_turn(turn)
    elif state.turns:
        with st.container(key="conversation", height=480, border=False, autoscroll=True):
            for turn in state.turns:
                show_turn(turn)
        with st.container(key="followup", gap="small"):
            question = composer("Ask a follow-up question…")
            export_notes(state.turns)
    else:
        question = welcome()
if question and question.strip():
    with st.bottom:
        ask(question.strip())
