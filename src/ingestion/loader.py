
from pathlib import Path
import pymupdf

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def _infer_category(path: Path) -> str:
    stem = path.stem.lower()

    for category in ("network", "windows", "linux", "database"):
        if category in stem:
            return category

    return "general"


def load_document(path: str | Path) -> list[dict]:
    """
    Load PDF or TXT documents.

    Returns:
        List of records containing:
        - text
        - metadata
    """

    file_path = Path(path)

    # 1. Validate file
    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    suffix = file_path.suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format: {suffix}"
        )

    document_id = file_path.stem
    category = _infer_category(file_path)

    records = []

    # 2. Load PDF
    if suffix == ".pdf":

        try:
            with pymupdf.open(file_path) as pdf:

                for page_index, page in enumerate(pdf, start=1):

                    records.append({
                        "text": page.get_text("text"),
                        "metadata": {
                            "source": file_path.name,
                            "document_id": document_id,
                            "page": page_index,
                            "category": category,
                        }
                    })

        except Exception as exc:
            raise RuntimeError(
                f"Failed to load PDF: {file_path}"
            ) from exc

    # 3. Load TXT
    elif suffix == ".txt":

        try:
            text = file_path.read_text(
                encoding="utf-8-sig"
            )

        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Cannot decode text file: {file_path}"
            ) from exc

        records.append({
            "text": text,
            "metadata": {
                "source": file_path.name,
                "document_id": document_id,
                "page": None,
                "category": category,
            }
        })

    return records
