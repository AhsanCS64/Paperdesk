"""PDF extraction, compact CPU embeddings and session-local retrieval."""
from __future__ import annotations

import hashlib
import io
import os
import re
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
import onnxruntime as ort
import requests
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from tokenizers import Tokenizer

MAX_FILES, MAX_PAGES, MAX_MB = 5, 100, 10
MAX_CHUNKS = 500
REPO = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ASSETS = {
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "onnx/model_quint8_avx2.onnx": "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
}


def get_asset(name):
    """Cache only public model weights. Check hashes before using downloaded data."""
    root = Path(os.getenv("PAPERDESK_CACHE", str(Path(tempfile.gettempdir()) / "paperdesk-minilm")))
    root.mkdir(exist_ok=True, parents=True)
    path = root / Path(name).name
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == ASSETS[name]:
        return path
    with requests.get(f"{REPO}{REVISION}/{name}", timeout=(6, 35)) as response:
        response.raise_for_status()
        data = response.content
    if hashlib.sha256(data).hexdigest() != ASSETS[name]:
        raise ValueError("The downloaded model failed verification.")
    with tempfile.NamedTemporaryFile(delete=False, dir=root) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)
    return path


class Encoder:
    def __init__(self):
        self.tokens = Tokenizer.from_file(str(get_asset("tokenizer.json")))
        self.tokens.enable_truncation(max_length=256)
        self.tokens.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(get_asset("onnx/model_quint8_avx2.onnx")),
                                          opts, providers=["CPUExecutionProvider"])

    def encode(self, texts):
        vectors = []
        for offset in range(0, len(texts), 12):
            batch = self.tokens.encode_batch(texts[offset:offset + 12])
            inputs = {
                "input_ids": np.asarray([t.ids for t in batch], dtype=np.int64),
                "attention_mask": np.asarray([t.attention_mask for t in batch], dtype=np.int64),
                "token_type_ids": np.asarray([t.type_ids for t in batch], dtype=np.int64),
            }
            hidden = self.model.run(None, {i.name: inputs[i.name] for i in self.model.get_inputs()})[0]
            mask = inputs["attention_mask"][:, :, None].astype(np.float32)
            pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)
            vectors.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-8))
        return np.ascontiguousarray(np.vstack(vectors), dtype=np.float32)


@dataclass(frozen=True)
class Passage:
    name: str
    page: int
    text: str


class UploadError(ValueError):
    """A user-facing message safe to show in the upload panel."""


def extract(files, *, page_text=None):
    """Return passages and optionally preserve each page's text, including blank pages."""
    if not 1 <= len(files) <= MAX_FILES:
        raise UploadError(f"Choose between 1 and {MAX_FILES} PDFs.")
    split = RecursiveCharacterTextSplitter(
        chunk_size=780, chunk_overlap=110, separators=["\n\n", ". ", "\n", " ", ""],
        keep_separator="end",
    )
    passages, seen, names, pages, skipped = [], set(), set(), 0, 0
    documents = {}
    for filename, data in files:
        name = re.sub(r"[\x00-\x1f]+", "", re.split(r"[/\\]", filename)[-1])[:150]
        if not name.lower().endswith(".pdf") or b"%PDF-" not in data[:1024]:
            raise UploadError("Choose valid PDF files only.")
        if len(data) > MAX_MB * 1024**2:
            raise UploadError(f"Each PDF must be at most {MAX_MB} MB.")
        digest = hashlib.sha256(data).digest()
        if digest in seen:
            continue
        seen.add(digest)
        if name.casefold() in names:
            raise UploadError("Two different PDFs have the same name. Rename one before uploading.")
        names.add(name.casefold())
        documents[name] = []
        start = len(passages)
        try:
            reader = PdfReader(io.BytesIO(data), strict=False)
            if reader.is_encrypted:
                raise UploadError("Please upload an unlocked PDF.")
            pages += len(reader.pages)
            if pages > MAX_PAGES:
                raise UploadError(f"Select at most {MAX_PAGES} pages across all PDFs.")
            for page_no, page in enumerate(reader.pages, 1):
                raw = page.extract_text() or ""
                raw = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])", "", raw)
                rows = [row.strip() for row in raw.splitlines() if row.strip()]
                if rows and rows[0].startswith("PAPERDESK") and "MACHINE LEARNING" in rows[0]:
                    rows = rows[2:]
                    if rows and rows[-1].startswith("Further reading"):
                        rows.pop()
                text = re.sub(r"\s+", " ", " ".join(rows)).strip()
                if page_text is not None:
                    documents[name].append(text)
                if not text:
                    skipped += 1
                    continue
                if len(text) > 35000:
                    raise UploadError("A page is unusually dense. Try a shorter PDF.")
                passages.extend(Passage(name, page_no, c) for c in split.split_text(text))
                if len(passages) > MAX_CHUNKS:
                    raise UploadError("This selection contains too much text. Try fewer pages.")
        except UploadError:
            raise
        except Exception:
            raise UploadError("One PDF could not be read. Check the file or export a fresh copy.") from None
        if len(passages) == start:
            raise UploadError("A PDF has no selectable text. Run OCR on scanned pages first.")
    if page_text is not None:
        page_text.update(documents)
    return passages, pages, skipped


STOP = set(("a an and are as at be been by can could did do does for from has have how i in into is it "
            "its me of on or our that the their they this those to what when where which who why with would "
            "about give explain tell you paper document pdf please main key there these them was were").split())


def tokens(text):
    return re.findall(r"[^\W_]+", text.casefold())


def terms(text):
    return set(tokens(text)) - STOP


def overview(question):
    return bool(re.search(r"summary|summari[sz]|overview|talking about|main idea|what is (?:this|the) (?:paper|document) about", question, re.I))


def contextual_query(question, turns):
    if turns and re.search(r"\b(it|its|that|they|those|them|this|their|also|what about|how about)\b", question, re.I):
        return question + " " + turns[-1]["question"][:300]
    return question


def query_terms(question, query):
    """Keep the current topic for follow-ups such as 'What does it do?'."""
    keywords = terms(question)
    context = terms(query) - keywords
    return keywords, context


def overlap(words, keywords, context):
    if not keywords:
        return len(context & words) / max(1, len(context))
    score = len(keywords & words) / len(keywords)
    if context:
        score += 0.25 * len(context & words) / len(context)
    return score


class Library:
    """Each session holds one index for its current set of uploads."""
    def __init__(self, passages, encoder):
        self.passages = passages
        self.words = [Counter(tokens(p.text)) for p in passages]
        self.encoder = encoder
        self.index = None
        if encoder is not None:
            matrix = encoder.encode([p.text for p in passages])
            self.index = faiss.IndexFlatIP(matrix.shape[1])
            self.index.add(matrix)

    def find(self, question, turns=(), count=5):
        query = contextual_query(question, turns)
        keywords, context = query_terms(question, query)
        broad = overview(question)
        similarity = np.zeros(len(self.passages), dtype=np.float32)
        if self.index is not None:
            vectors = self.encoder.encode([question, query] if question != query else [question])
            vector = 0.75 * vectors[:1] + 0.25 * vectors[-1:]
            distances, ids = self.index.search(vector, len(self.passages))
            similarity[ids[0]] = distances[0]
        scores = []
        for i, passage in enumerate(self.passages):
            words = self.words[i]
            lexical = overlap(words.keys(), keywords, context)
            matches = (keywords or context) & words.keys()
            # Break ties in favor of pages that discuss the topic repeatedly.
            repeats = sum(min(words[w] - 1, 4) for w in matches) / max(1, len(matches))
            score = float(similarity[i]) + 0.42 * lexical + 0.01 * repeats
            if broad and (i == 0 or passage.name != self.passages[i-1].name):
                score += 1.2
            if broad or matches or similarity[i] >= 0.32:
                scores.append((score, i))
        ranked = [self.passages[i] for _, i in sorted(scores, key=lambda t: -t[0])]
        # Prefer distinct files for comparisons and distinct pages for ordinary questions.
        compare = broad or bool(re.search(r"\b(compare|both|across|differ\w*)\b", question, re.I))
        if compare and not ranked:
            return self.find("Give me an overview", count=count)
        selected, keys = [], set()
        for p in ranked:
            key = p.name if compare else (p.name, p.page)
            if key not in keys:
                keys.add(key)
                selected.append(p)
        return (selected + [p for p in ranked if p not in selected])[:count]


def opening_quote(text):
    """Keep the overview contiguous, including short sentences between longer ones."""
    end = None
    for match in re.finditer(r"[.!?](?=\s|$)", text):
        if match.end() > 720:
            break
        if end and end >= 80:
            return text[:match.end()]
        end = match.end()
    if end and end >= 80:
        return text[:end]
    return text[:720] + ("…" if len(text) > 720 else "")


def excerpts(question, passages, encoder=None, turns=()):
    """Select complete source sentences without inventing a generated answer."""
    if not passages:
        return "I couldn't find a matching passage. Try using a name or phrase from the PDF."
    query = contextual_query(question, turns)
    keywords, context = query_terms(question, query)
    lines, used, pool = [], set(), []
    broad = overview(question)
    for number, p in enumerate(passages, 1):
        if broad:
            if p.name not in used:
                used.add(p.name)
                lines.append(f"“{opening_quote(p.text)}” [{number}]")
            continue
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", p.text)
        candidates = [s for s in sentences if len(s) >= 32
                      and s.endswith((".", "!", "?")) and s[0].isupper()]
        if not candidates:
            if number > 1:
                continue
            candidates = [p.text[:350] + ("…" if len(p.text) > 350 else "")]
        pool.extend((number, s) for s in candidates[:9])
    if broad:
        return "\n\n".join(lines)
    scores = np.zeros(len(pool))
    if encoder is not None:
        matrix = encoder.encode([query] + [s for _, s in pool])
        scores = matrix[1:] @ matrix[0]
    ranked = sorted(((float(sim) + 0.30 * overlap(terms(s), keywords, context), n, s)
                     for sim, (n, s) in zip(scores, pool)), key=lambda row: -row[0])
    comparison = re.search(r"\b(compare|both|across|differ\w*)\b", question, re.I)
    if comparison:
        ranked.sort(key=lambda row: row[1])
    for score, number, sentence in ranked:
        filename = passages[number - 1].name
        if comparison and filename in used:
            continue
        if not comparison and (score < ranked[0][0] * .72 or sentence in used):
            continue
        used.update([sentence, filename])
        lines.append(f"“{sentence}” [{number}]")
        if len(lines) == (5 if comparison else 2):
            break
    return "\n\n".join(lines) or "No relevant sentence found. Try another question."
