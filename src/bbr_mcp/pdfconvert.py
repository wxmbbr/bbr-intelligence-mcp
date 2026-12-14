"""Bridge to the BBR PDF Converter (a separate local app, e.g. ~/Homedevelopment/BBR_PDF_Converter).

The converter turns PDFs into Markdown with headings, tables and
``<!-- SOURCE_PDF_PAGE: n -->`` page markers, using PyMuPDF4LLM (fast), Docling
(complex tables, ETAs) or OCRmyPDF (scans). That is better input for chunking than
plain pypdf text.

It runs in its own Python environment (it needs Python 3.12 for Docling), so it is
called as a separate process with that folder's ``.venv/bin/python``; nothing is
installed into this project. Results are cached in ``BBR_DATA_DIR/converted`` by file
hash, so re-indexing does not convert again. Set ``BBR_PDF_CONVERTER`` to the folder.

Engines (``BBR_PDF_CONVERTER_ENGINE``): ``fast`` (default; exact page numbers),
``auto`` (the converter's own choice), ``docling`` (best tables; page numbers are
approximate) or ``ocr``.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

SCRIPT = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import converter
src, out, engine = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
result = converter.convert_one(src, out, converter.FileOptions(engine=engine, mark_pages=True), "converted")
print(json.dumps({"engine": result["engine"], "pages": result["pages"], "warnings": result["warnings"]}))
"""

ENGINES = {"fast", "auto", "docling", "ocr"}


class ConverterError(RuntimeError):
    pass


class BBRPdfConverter:
    def __init__(self, folder: str | Path, data_dir: str | Path, engine: str = "fast",
                 python: str | None = None, timeout: int = 1800):
        self.folder = Path(folder).expanduser()
        if not (self.folder / "converter.py").exists():
            raise ConverterError(f"BBR PDF Converter not found in {self.folder} (no converter.py)")
        self.python = Path(python) if python else self.folder / ".venv" / "bin" / "python"
        if not self.python.exists():
            raise ConverterError(f"The converter's Python was not found: {self.python}. "
                                 "Run its Install.command first.")
        if engine not in ENGINES:
            raise ConverterError(f"BBR_PDF_CONVERTER_ENGINE must be one of {sorted(ENGINES)}")
        self.engine = engine
        self.timeout = timeout
        self.cache = Path(data_dir) / "converted"
        self.last_info: dict = {}

    @property
    def label(self) -> str:
        return f"BBR PDF Converter ({self.engine})"

    def __call__(self, filename: str, data: bytes, cache_key: str) -> str:
        cached = self.cache / f"{cache_key}-{self.engine}.md"
        if cached.exists():
            return cached.read_text("utf-8")
        with tempfile.TemporaryDirectory(prefix="bbr-convert-") as tmp:
            source = Path(tmp) / "source.pdf"
            source.write_bytes(data)
            out = Path(tmp) / "out"
            proc = subprocess.run(
                [str(self.python), "-c", SCRIPT, str(self.folder), str(source), str(out), self.engine],
                capture_output=True, text=True, timeout=self.timeout, cwd=str(self.folder), check=False,
            )
            if proc.returncode != 0:
                lines = (proc.stderr or proc.stdout).strip().splitlines()
                raise ConverterError(f"PDF converter failed on {filename}: {lines[-1] if lines else 'no output'}")
            try:
                self.last_info = json.loads(proc.stdout.strip().splitlines()[-1])
            except (ValueError, IndexError):
                self.last_info = {}
            markdown = (out / "converted.md").read_text("utf-8")
        self.cache.mkdir(parents=True, exist_ok=True)
        cached.write_text(markdown, "utf-8")
        return markdown


def make_pdf_converter(settings):
    """The converter bridge, or None (pypdf is used) when it is not set up. A broken
    setting is reported in ``settings.pdf_converter_error`` instead of stopping the app."""
    settings.pdf_converter_error = ""
    if not settings.pdf_converter:
        return None
    try:
        return BBRPdfConverter(settings.pdf_converter, settings.data_dir, settings.pdf_converter_engine)
    except ConverterError as exc:
        settings.pdf_converter_error = str(exc)
        print(f"Warning: {exc} -- reading PDFs with pypdf instead.")
        return None
