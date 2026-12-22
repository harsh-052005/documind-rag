# DocuMind

**[Try the free browser demo ↗](https://documind-harsh-demo.vercel.app/)**

Search sample notes, paste text or open TXT, Markdown, CSV and JSON files locally. The [standalone demo](demo/index.html) ranks exact keyword matches and cites source lines. It runs without sign-in or Gemini. The full app below supports additional formats and generated answers.

DocuMind is a multimodal retrieval-augmented generation (RAG) app. Add documents, voice memos, or images to a session, inspect the text extracted from each source, and ask questions with traceable quotes. Passage search uses local MiniLM embeddings. Cited answers use Gemini with the retrieved passages.

## Run locally

Use Python 3.14. From the repository root, run:

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# For a new checkout, create .env from .env.example and enter your Gemini API key.
streamlit run app.py --server.address 127.0.0.1
```

Open [localhost:8501](http://localhost:8501). On first use the embedding model downloads from Hugging Face. Text ingestion and passage search work without a Gemini key once the model is cached. A clean checkout has a sample document. Only local mode explicitly bound to a loopback address can use the private Chroma index. Paid mode and other bindings use the public sample until a session adds uploads.

## Working with several files

1. Upload one or more files or record a voice memo, then select **Add to library**. Repeat to add another batch. The library accepts up to 12 distinct files, 12 MB each.
2. Open **Indexed text** to check each extraction. Audio uses a speech-only transcription prompt. Re-add any recording indexed with an older version to replace its old transcript.
3. Select the files to search, or leave the filter empty for all session files. Passage search ranks matching excerpts across the selected files using both local embeddings and exact terms. Expand an excerpt to read the full passage. Type a question or record it using the microphone in the question box. Gemini transcribes spoken queries, then the same local retrieval handles the text.
4. Ask for a summary to get a separate result per source. Summaries sample up to four passages across each file. For a specific question, choose **Answer separately for each file** to use the best matching passages within each source. An insufficient-evidence or service message stays attached to its file.
5. Expand the retrieved passages to check the evidence. The app verifies quote text and citation indices. Whether a quote supports the model’s interpretation still requires judgment.

### File support

| Input | Indexed content |
| --- | --- |
| Text, Markdown, CSV, JSON and other UTF-8 or BOM-marked UTF-16 files | Decoded text |
| PDF | Page text, with Gemini extraction on pages lacking a text layer. Limit 100 pages. |
| DOCX, PPTX, XLSX | Word body text and tables, slide text, or sheet cell values. Embedded media is separate. |
| Legacy DOC | macOS textutil or antiword in the Linux image |
| RTF, ODT, HTML | macOS textutil conversion. For portable formatting, export to PDF or DOCX. |
| Photos, audio and short videos | Gemini transcription or visual extraction for the media types listed in documind/readers.py |

Uploads, embeddings, extracted passages and the most recent 20 question/answer pairs are held in the Streamlit session. Reconnecting can start a fresh session. Gemini receives uploaded media and scanned-page images for extraction. Cited answers send the question and numbered excerpts to Gemini. DocuMind attaches filenames and section labels to the returned citations on the server. A passage can itself contain identifying information. Typed passage search runs on the DocuMind server. Original private indexes and credentials are excluded from the container and Git.

## Host a paid instance

The Docker image defaults to **paid mode**. Each sign-in uses Google OIDC with a verified email. The app checks Stripe for an active subscription to the configured recurring price for that email. Stripe handles checkout. The operator chooses the currency, price, billing interval and cancellation terms in their own Stripe account.

1. Configure a recurring Stripe price and a subscription Payment Link for it. Set up a Stripe-hosted customer portal for subscribers to manage cancellation and payment methods. Give customers the portal link. Use test mode before switching to live credentials.
2. Register your HTTPS domain with Google OIDC. Use the exact callback `https://YOUR-DOMAIN/oauth2callback`. Provide a private Streamlit secrets file with the following shape. Generate a unique random cookie secret.

   ```toml
   [auth]
   redirect_uri = "https://YOUR-DOMAIN/oauth2callback"
   cookie_secret = "REPLACE_WITH_RANDOM_SECRET"
   client_id = "YOUR_GOOGLE_CLIENT_ID"
   client_secret = "YOUR_GOOGLE_CLIENT_SECRET"
   server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
   ```
3. Set runtime environment variables from `.env.example`. For hosted service set `DOCUMIND_MODE=paid` and supply the Gemini key, Stripe restricted key (read customers and subscriptions), recurring price ID, and matching Payment Link. Match the subscription email to the verified sign-in email. Entitlement checks are cached for up to 60 seconds. Each model request reserves one call against the account’s UTC daily allowance, including media extraction, each scanned page, and each per-file answer.
4. Build and run one persistent instance behind an HTTPS reverse proxy that supports WebSockets. Mount the secrets file read-only and a writable persistent volume for usage counters. The build fetches CPU PyTorch and caches the embedding model. The runtime listens on port 8501.

   ```sh
   docker build -t documind .
   docker run -d --name documind --restart unless-stopped \
     --env-file /secure/documind.env -e DOCUMIND_MODE=paid \
     -v /secure/secrets.toml:/app/.streamlit/secrets.toml:ro \
     -v documind-usage:/app/runtime \
     -p 127.0.0.1:8501:8501 documind
   ```

5. Check `/_stcore/health` and exercise sign-in, payment, cancellation, budget exhaustion and a mixed upload on the deployed host. Set provider spending limits and alerts. Model calls vary in cost with file size and media duration. Publish customer terms, privacy and refund information for your service. For multiple replicas, move usage accounting to a shared transactional database and configure WebSocket session affinity.

Read the [Streamlit identity configuration](https://docs.streamlit.io/develop/concepts/connections/authentication), [Docker deployment guide](https://docs.streamlit.io/deploy/tutorials/docker), and [Stripe subscription API](https://docs.stripe.com/api/subscriptions/list).

## Repository layout and checks

- `app.py` is the Streamlit entry point and evidence workflow.
- `documind/` contains format readers, source selection, subscription access and quota accounting.
- `assets/` contains the app header. `docs/sample.txt` is the published sample.
- `scripts/legacy/` preserves earlier CLI experiments. Run them from the repository root. The legacy ingestion script rebuilds its local Chroma collection.
- `tests/` contains offline regression checks. Run `python -m unittest discover -s tests -v`.
- `.github/workflows/check.yml` builds the Linux container, runs tests and checks server health on pushes and pull requests.

The application image includes only explicitly listed runtime files. Keep deployment credentials in your host’s secret store. For data flows, private vulnerability reporting and source archive verification, see [Security and privacy](SECURITY.md).
