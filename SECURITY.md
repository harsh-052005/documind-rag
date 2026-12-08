# Security and privacy

Please report suspected vulnerabilities through the repository’s **Security → Report a vulnerability** form when available. Keep reports private and use synthetic examples. Omit credentials, personal documents, audio recordings, and customer information.

## Data handling

| Action | Where the data goes |
| --- | --- |
| Upload and index text | The DocuMind server holds extracted passages and embeddings in the session. |
| Index audio, images, video, or scanned pages | Google Gemini receives the media or scanned-page images for extraction. |
| Ask by voice | Google Gemini receives the recording for transcription. |
| Search passages using typed text | The DocuMind server ranks excerpts across the selected sources. |
| Request a cited answer | Google Gemini receives the question and numbered excerpts. DocuMind attaches source filenames and section labels on the server. |
| Use paid access | Google authenticates the account. Stripe receives the verified email for subscription checks and checkout. The local usage database records a hash of the account email, the UTC day and the call count. |

Hosts control HTTPS, request logs, backups, and provider account settings. Clearing a chat removes its displayed history from the active session. Data already transmitted to service providers is subject to their retention settings and terms.

## Release verification

The **Attest source** workflow produces a signed provenance record for the source archive from a push to main. This records the publishing repository, workflow identity, commit and artifact digest. Independent security or compliance certification requires a separate assessment.

Download the archive from that run and verify its signature with the GitHub CLI:

```sh
gh run download RUN_ID --repo harsh-052005/documind-rag --name documind-source
gh attestation verify documind-source.tar.gz --repo harsh-052005/documind-rag
```
