# Paperdesk

Ask questions about one or more PDFs, check the supporting pages and download your reading notes. Open the app with no files selected to try the three-page LoRA field guide.

## Start on Windows

Double-click **Run Paperdesk.cmd**. The launcher uses a project-specific Python 3.13 environment and opens the app in your browser. A fresh setup needs internet access. Keep the terminal open while using the app and press Ctrl+C there to stop it.

To install manually, run these commands in the project folder with Python 3.13 installed.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

On Linux or macOS, use `python3.13 -m venv .venv` and substitute `.venv/bin/python` for the Windows interpreter above. Open the local URL printed by Streamlit. After changing requirements, rerun the pip command.

## Deploy on Streamlit Community Cloud

1. Use **this folder** as the root of a GitHub repository. Include `app.py`, `answers.py`, `search.py`, `style.css`, `paperdesk-logo.png`, `reading-landscape.png`, `requirements.txt`, `sample/`, `tests/`, the README, launcher, `.gitignore` and `.streamlit/config.toml`. The sample PDF is required. Keep `.venv`, personal PDFs and actual secrets out of Git.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), choose **Create app**, select the repository and branch, then set the main file to `app.py`. Select Python **3.13** in Advanced settings. Choose visibility appropriate for your audience. [Deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
3. Leave secrets blank for the key-free version. Choose **Deploy**. Try “What does rank control?” and open the first source. It should point to page 2 of the guide.
4. If the hosting service cannot download the model, the app uses keyword search. Select **Retry semantic search** when the connection recovers.

## Optional generated answers

The default mode selects verbatim sentences. It works without an AI account. For generated answers, use [Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/get-started/rest-api/) with the Workers Free plan. The [free allocation](https://developers.cloudflare.com/workers-ai/platform/pricing/) is shared by users of the account. Keep the account on the free plan to avoid paid usage. An unrestricted public app can exhaust the allowance.

Add two values in [Streamlit Secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management) or copy `.streamlit/secrets.example.toml` to `.streamlit/secrets.toml` for local development. Set `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN`. Use a token scoped to Workers AI on your account. Environment variables with these names also work. Restart the app, then switch on **Cloudflare AI**. Never put a real token in the example file.

The default model is [Llama 3.2 3B Instruct](https://developers.cloudflare.com/workers-ai/models/llama-3.2-3b-instruct/). Set `CLOUDFLARE_MODEL` to use another compatible Workers AI chat model. If the service is unavailable, over quota or returns unusable citation numbers, Paperdesk shows source excerpts instead. Check claims against the original PDF. A valid reference number alone cannot verify the meaning of a claim.

## How it works

- The Streamlit server reads uploads with pypdf. LangChain splits each page separately. Text-only PDFs work best. Use OCR before uploading scans. The limits are 5 files, 10 MB per file, 100 total pages and 500 chunks.
- The first question downloads and verifies about 23 MB of public [MiniLM weights](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and a tokenizer. ONNX Runtime computes 384-dimensional vectors on the CPU. FAISS ranks the normalized vectors along with keyword matches. English retrieval is the primary use case.
- Choose **Add PDFs** to start a library. Click a document or the page count in the question box to read extracted text. In **View sources**, click a page number to see the cited passage in context. Download the PDF from the reader for the original layout and figures.
- **Save** keeps an answer and its sources in **Saved** for this session. **Download notes** exports the current chat or the saved answers, depending on which tab is open. **New chat** keeps the selected PDFs, index and saved answers.
- The model is shared across sessions. The documents, vector index, saved answers and last 30 chat turns belong to one session. **Manage PDFs** lets you add or remove files. Changing the selection clears the chat and saved answers. Download your notes before switching documents or closing the session. Remove all uploads to return to the sample.
- The app does not intentionally save uploaded documents to disk. On a hosted deployment, the Streamlit host processes them. AI mode sends the question, up to three recent turns, source filenames, page numbers and retrieved passages to Cloudflare. Use only documents you have permission to process. Avoid confidential files on a public demo.

## Test

Run `python -m unittest discover -s tests -v` in the project environment. Set `TEST_MINILM=1` to include the real embedding and FAISS test. The Workers AI tests use simulated responses and consume no credits.

The original sample guide is based on [Hu et al., Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). Its parameter counts are a worked example.
