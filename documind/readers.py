"""Read uploaded files into searchable, source-labelled sections."""
from io import BytesIO
from pathlib import Path
import json
import shutil
import subprocess
from threading import Lock
from zipfile import ZipFile

from google.genai import types

PDF_LOCK = Lock()
MAX_BYTES = 12 * 1024 * 1024
MEDIA = {
    ".mp3": "audio/mpeg", ".wav": "audio/wav", ".m4a": "audio/mp4",
    ".aac": "audio/aac", ".ogg": "audio/ogg", ".flac": "audio/flac",
    ".aiff": "audio/aiff", ".webm": "video/webm", ".mp4": "video/mp4",
    ".mov": "video/quicktime", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".png": "image/png", ".webp": "image/webp", ".heic": "image/heic",
    ".heif": "image/heif",
}


def describe_media(data, mime, client, model, charge=None):
    if client is None:
        raise ValueError("Connect a Gemini key to read media or scanned pages.")
    if charge:
        charge()
    part = types.Part.from_bytes(data=data, mime_type=mime)
    if mime.startswith("audio/"):
        response = client.models.generate_content(
            model=model,
            config={"response_mime_type": "application/json", "response_schema": {
                "type": "OBJECT", "properties": {"transcript": {"type": "STRING"}},
                "required": ["transcript"]}},
            contents=["Transcribe every intelligible spoken word in its original language. "
                      "Put only the actual words spoken in transcript. Omit commentary, descriptions "
                      "of speakers and summaries. If no words are intelligible, return an empty string.", part],
        )
        payload = json.loads(response.text or "{}")
        text = payload.get("transcript", "")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("No intelligible speech was found. Try a clearer recording.")
        return text.strip()
    response = client.models.generate_content(
        model=model, contents=["Extract visible text and specific facts. For video also transcribe "
                               "intelligible speech verbatim. Omit commentary about this task.", part]
    )
    if not response.text:
        raise ValueError("No readable content was returned for this media.")
    return response.text


def read_sections(name, data, client, model, charge=None):
    ext = Path(name).suffix.lower()
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Choose a non-empty file under 12 MB.")
    if ext in MEDIA:
        mime = MEDIA[ext]
        label = "Transcript" if mime.startswith("audio/") else "Media description"
        return [(label, describe_media(data, mime, client, model, charge))]
    if ext == ".pdf":
        import pypdfium2 as pdfium
        sections = []
        with PDF_LOCK, pdfium.PdfDocument(data) as pdf:
            if len(pdf) > 100:
                raise ValueError("Split PDFs longer than 100 pages before uploading.")
            for number, page in enumerate(pdf, 1):
                text_page = page.get_textpage()
                text = text_page.get_text_bounded()
                text_page.close()
                if not text.strip():
                    output = BytesIO()
                    scale = min(2, 1800 / max(page.get_size()))
                    page.render(scale=scale).to_pil().convert("RGB").save(output, "JPEG")
                    text = describe_media(output.getvalue(), "image/jpeg", client, model, charge)
                sections.append((f"Page {number}", text))
                page.close()
        return sections
    if ext in {".docx", ".pptx", ".xlsx"}:
        with ZipFile(BytesIO(data)) as archive:
            if sum(item.file_size for item in archive.infolist()) > 80 * 1024 * 1024:
                raise ValueError("This Office file is too large when unpacked.")
    if ext == ".docx":
        from docx import Document
        doc = Document(BytesIO(data))
        lines = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            lines.extend(" | ".join(c.text for c in row.cells) for row in table.rows)
        return [("Document", "\n".join(lines))]
    if ext == ".pptx":
        from pptx import Presentation
        return [(f"Slide {n}", "\n".join(shape.text for shape in slide.shapes if shape.has_text_frame))
                for n, slide in enumerate(Presentation(BytesIO(data)).slides, 1)]
    if ext == ".xlsx":
        from openpyxl import load_workbook
        book = load_workbook(BytesIO(data), read_only=True, data_only=True)
        try:
            return [(sheet.title, "\n".join(" | ".join(str(v) if v is not None else "" for v in row)
                                            for row in sheet.values)) for sheet in book]
        finally:
            book.close()
    if ext in {".doc", ".rtf", ".odt", ".html", ".htm"} and shutil.which("textutil"):
        fmt = "html" if ext == ".htm" else ext[1:]
        result = subprocess.run(["textutil", "-format", fmt, "-convert", "txt", "-encoding",
                                 "UTF-8", "-stdin", "-stdout", "-noload"], input=data,
                                capture_output=True, timeout=30, check=True)
        return [("Document", result.stdout.decode("utf-8"))]
    if ext == ".doc" and shutil.which("antiword"):
        result = subprocess.run(["antiword", "-"], input=data, capture_output=True,
                                timeout=30, check=True)
        return [("Document", result.stdout.decode("utf-8", errors="replace"))]
    try:
        encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        text = data.decode(encoding)
        if any(ord(c) < 32 and c not in "\r\t\n\f" for c in text):
            raise ValueError
    except (UnicodeError, ValueError):
        raise ValueError("Unsupported binary format. Export as PDF, text, or a supported media file.") from None
    return [("Text", text)]


def passages(sections):
    result = []
    for label, text in sections:
        words = text.split()
        for start in range(0, len(words), 110):
            if len(result) >= 600:
                raise ValueError("Split this file into smaller parts before indexing.")
            result.append((label, " ".join(words[start:start + 140])))
            if start + 140 >= len(words):
                break
    if not result:
        raise ValueError("No readable text was found in this file.")
    return result
