import io
import json
import os
import re
import tempfile
import uuid
import zipfile
from pathlib import Path
from typing import List

import fitz
from docx import Document
from flask import Flask, abort, flash, redirect, render_template, request, send_file, url_for
from PIL import Image
from pdf2image import convert_from_path
from rapidocr_onnxruntime import RapidOCR
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret")
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024

ocr = RapidOCR()


def normalize_tamil_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = text.strip()
    return text


def extract_pdf_text(pdf_path: Path) -> str:
    doc = fitz.open(pdf_path)
    text_parts: List[str] = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        page_text = page.get_text("text")
        if page_text and page_text.strip():
            text_parts.append(page_text)
            continue
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        img_bytes = pix.tobytes("png")
        result, _ = ocr(img_bytes)
        if result:
            page_text = "\n".join([r[1] for r in result if r and len(r) > 1])
        else:
            page_text = ""
        text_parts.append(page_text)
    doc.close()
    return normalize_tamil_text("\n\n".join(text_parts))


def build_docx(text: str, output_path: Path) -> None:
    doc = Document()
    doc.add_paragraph(text)
    doc.save(output_path)


def build_pdf(text: str, output_path: Path) -> None:
    c = canvas.Canvas(str(output_path), pagesize=letter)
    width, height = letter
    lines = text.splitlines() or [""]
    text_object = c.beginText(40, height - 40)
    text_object.setFont("Helvetica", 10)
    for line in lines:
        if text_object.getY() < 40:
            c.drawText(text_object)
            c.showPage()
            text_object = c.beginText(40, height - 40)
            text_object.setFont("Helvetica", 10)
        text_object.textLine(line)
    c.drawText(text_object)
    c.save()


def create_output_bundle(text: str, base_name: str) -> bytes:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        txt_path = tmp_path / f"{base_name}.txt"
        docx_path = tmp_path / f"{base_name}.docx"
        pdf_path = tmp_path / f"{base_name}.pdf"
        txt_path.write_text(text, encoding="utf-8")
        build_docx(text, docx_path)
        build_pdf(text, pdf_path)
        zip_bytes = io.BytesIO()
        with zipfile.ZipFile(zip_bytes, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(txt_path, txt_path.name)
            zf.write(docx_path, docx_path.name)
            zf.write(pdf_path, pdf_path.name)
        return zip_bytes.getvalue()


def prepare_outputs(text: str, base_name: str) -> tuple[str, Path]:
    job_id = uuid.uuid4().hex
    output_dir = Path(tempfile.gettempdir()) / "tamil_pdf_ocr" / job_id
    output_dir.mkdir(parents=True, exist_ok=True)
    txt_path = output_dir / f"{base_name}.txt"
    docx_path = output_dir / f"{base_name}.docx"
    pdf_path = output_dir / f"{base_name}.pdf"
    zip_path = output_dir / f"{base_name}_outputs.zip"
    txt_path.write_text(text, encoding="utf-8")
    build_docx(text, docx_path)
    build_pdf(text, pdf_path)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(txt_path, txt_path.name)
        zf.write(docx_path, docx_path.name)
        zf.write(pdf_path, pdf_path.name)
    metadata = {"base_name": base_name}
    (output_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return job_id, output_dir


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "file" not in request.files or request.files["file"].filename == "":
            flash("Please upload a PDF file")
            return redirect(url_for("index"))

        uploaded = request.files["file"]
        if not uploaded.filename.lower().endswith(".pdf"):
            flash("Only PDF files are supported")
            return redirect(url_for("index"))

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            uploaded.save(tmp.name)
            pdf_path = Path(tmp.name)

        try:
            text = extract_pdf_text(pdf_path)
            if not text:
                flash("No text could be extracted from the PDF")
                return redirect(url_for("index"))
            base_name = Path(uploaded.filename).stem
            job_id, output_dir = prepare_outputs(text, base_name)
            return render_template("results.html", job_id=job_id, base_name=base_name)
        finally:
            if pdf_path.exists():
                pdf_path.unlink(missing_ok=True)

    return render_template("index.html")


@app.route("/download/<job_id>/<file_type>")
def download_file(job_id: str, file_type: str):
    output_dir = Path(tempfile.gettempdir()) / "tamil_pdf_ocr" / job_id
    metadata_path = output_dir / "metadata.json"
    if not metadata_path.exists():
        abort(404)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    base_name = metadata.get("base_name", "output")
    allowed_types = {"txt", "docx", "pdf", "zip"}
    if file_type not in allowed_types:
        abort(404)
    file_name = f"{base_name}.{file_type}"
    if file_type == "zip":
        file_name = f"{base_name}_outputs.zip"
    file_path = output_dir / file_name
    if not file_path.exists():
        abort(404)
    return send_file(file_path, as_attachment=True, download_name=file_name)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), debug=False)
