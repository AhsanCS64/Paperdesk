from io import BytesIO
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from pypdf import PdfReader, PdfWriter
from streamlit.testing.v1 import AppTest

from answers import DEFAULT_MODEL, generate
from search import Encoder, Library, Passage, contextual_query, excerpts, extract

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = (ROOT / "sample" / "LoRA field guide.pdf").read_bytes()


class ReadingTests(unittest.TestCase):
    def test_reader_keeps_blank_pages_and_rejects_partial_updates(self):
        pdf = PdfWriter()
        pdf.add_blank_page(width=240, height=480)
        pdf.add_page(PdfReader(BytesIO(SAMPLE)).pages[1])
        data = BytesIO()
        pdf.write(data)
        documents = {}
        items, pages, skipped = extract([("guide.pdf", data.getvalue())], page_text=documents)
        self.assertEqual((pages, skipped, items[0].page), (2, 1, 2))
        self.assertEqual(documents["guide.pdf"][0], "")
        self.assertIn(items[0].text, documents["guide.pdf"][1])
        with self.assertRaises(ValueError):
            extract([("sample.pdf", SAMPLE), ("bad.pdf", b"bad")], page_text=documents)
        self.assertEqual(list(documents), ["guide.pdf"])

    @patch.dict(os.environ, {"CLOUDFLARE_ACCOUNT_ID": "a" * 32, "CLOUDFLARE_API_TOKEN": "test-token"})
    @patch("search.Encoder.__init__", side_effect=OSError("offline"))
    @patch("answers.requests.post")
    def test_saved_answer_survives_new_chat_and_can_be_removed(self, post, _encoder):
        post.return_value.json.return_value = {"success": True, "result": {"response": "Answer [1]"}}
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        app.toggle[0].set_value(True).run()
        app.button(key="prompt1").click().run()
        self.assertFalse(app.exception)
        app.button(key="save-1").click().run()
        app.button(key="new").click().run()
        self.assertFalse(app.session_state["turns"])
        saved = app.session_state["saved"][1]
        self.assertEqual(saved["mode"], "Cloudflare AI")
        self.assertEqual(saved["sources"][0].page, 2)
        next(b for b in app.button if b.label == "Saved (1)").click().run()
        app.button(key="save-1").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.session_state["saved"])
        post.assert_called_once()

    def test_page_metadata_and_deduplication(self):
        items, pages, skipped = extract([("sample.pdf", SAMPLE), ("copy.pdf", SAMPLE)])
        self.assertEqual((pages, skipped), (3, 0))
        self.assertEqual({p.page for p in items}, {1, 2, 3})
        self.assertIn("original weights stay frozen", items[0].text)
        self.assertIn("optimizer", items[-1].text)

    def test_bad_uploads(self):
        for files in [[], [("x.pdf", b"bad")], [("x.exe", SAMPLE)], [("x.pdf", SAMPLE)] * 6,
                      [("a.pdf", SAMPLE), ("A.pdf", SAMPLE + b" ")]]:
            with self.subTest(count=len(files)), self.assertRaises(ValueError):
                extract(files)

    def test_scanned_locked_and_long_files(self):
        for count, locked in [(1, False), (1, True), (101, False)]:
            pdf = PdfWriter()
            for _ in range(count):
                pdf.add_blank_page(width=240, height=480)
            if locked:
                pdf.encrypt("test")
            output = BytesIO()
            pdf.write(output)
            with self.assertRaises(ValueError):
                extract([("example.pdf", output.getvalue())])

    def test_keyword_fallback(self):
        library = Library(extract([("guide.pdf", SAMPLE)])[0], None)
        self.assertEqual(library.find("optimizer")[0].page, 3)
        self.assertEqual(library.find("Saturn"), [])
        self.assertIn("couldn't", excerpts("Saturn", []))

    def test_multiple_files_and_followup(self):
        items, pages, _ = extract([("a.pdf", SAMPLE), ("b.pdf", SAMPLE + b"\n")])
        self.assertEqual(pages, 6)
        sources = Library(items, None).find("Give me an overview")
        self.assertEqual({p.name for p in sources[:2]}, {"a.pdf", "b.pdf"})
        self.assertIn("rank", contextual_query("What about it?", [{"question": "What is rank?"}]))

    def test_keyword_followup_keeps_topic(self):
        library = Library(extract([("guide.pdf", SAMPLE)])[0], None)
        history = [{"question": "What does rank control?"}]
        question = "What about it?"
        hits = library.find(question, history)
        self.assertEqual(hits[0].page, 2)
        self.assertIn("rank", excerpts(question, hits, turns=history).lower())
        self.assertEqual(library.find("What about Saturn?", history), [])

    def test_overview_quotes_are_contiguous_and_cited(self):
        items = extract([("guide.pdf", SAMPLE)])[0]
        hits = Library(items, None).find("Give me an overview")
        answer = excerpts("Give me an overview", hits)
        self.assertTrue(answer.endswith("” [1]"))
        self.assertIn(answer.split("”")[0][1:], hits[0].text)

    @patch("answers.requests.post")
    def test_api_uses_recent_turns_and_checks_citations(self, post):
        history = [dict(question=str(i), answer="earlier") for i in range(8)]
        args = ("a" * 32, "test-token", DEFAULT_MODEL, "Why?", history, [Passage("a.pdf", 2, "Evidence")])
        post.return_value.json.return_value = {"success": True, "result": {"response": "Example [1]"}}
        self.assertEqual(generate(*args), "Example [1]")
        message = post.call_args.kwargs["json"]["messages"][1]["content"]
        self.assertNotIn("test-token", message)
        self.assertEqual(message.count("earlier"), 3)
        for text in ("No reference", "Made up [7]", ""):
            post.return_value.json.return_value["result"]["response"] = text
            with self.assertRaises(ValueError):
                generate(*args)

    @unittest.skipUnless(os.getenv("TEST_MINILM"), "Set TEST_MINILM=1 to exercise actual ONNX weights")
    def test_real_search(self):
        encoder = Encoder()
        library = Library(extract([("guide.pdf", SAMPLE)])[0], encoder)
        self.assertEqual(library.index.d, 384)
        for q, page, word in [("What does rank control?", 2, "rank"),
                              ("Why does LoRA use less training memory?", 3, "optimizer"),
                              ("How does LoRA adapt a model?", 1, "model")]:
            hits = library.find(q)
            answer = excerpts(q, hits, encoder)
            self.assertEqual(hits[0].page, page)
            self.assertIn(word, answer.lower())
            self.assertIn("[1]", answer)
            print(q, answer)

    @patch.dict(os.environ, {"CLOUDFLARE_ACCOUNT_ID": "", "CLOUDFLARE_API_TOKEN": ""})
    @patch("search.Encoder.__init__", side_effect=OSError("offline"))
    def test_no_secrets_or_network(self, _mock):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertTrue(app.toggle[0].disabled)
        app.chat_input[0].set_value("What does rank control?").run()
        self.assertFalse(app.exception)
        self.assertIn("Rank", app.session_state["turns"][0]["answer"])
        next(b for b in app.button if b.label == "New chat").click().run()
        self.assertEqual(app.session_state["turns"], [])
