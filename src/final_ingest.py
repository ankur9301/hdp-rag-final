"""
ingest.py — v2
Builds a clean Chroma vector database.
Filters out binary, corrupted, off-topic, and blocked content BEFORE embedding.
"""
from pathlib import Path
import re, time
from urllib.parse import urljoin
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# ---------------- CONFIG ----------------
SCRAPED_DIRS = [
    Path("scraped_final_www_preeclampsia_org"),
    Path("scraped_final_acog_womens_health"),
    # Path("scraped_final_www_acog_org"),  # uncomment when ready
]

DB_DIR = "chroma_db_dual"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

BASE_URLS = {
    "preeclampsia_org": "https://www.preeclampsia.org/",
    "acog_womens_health": "https://www.acog.org/womens-health/",
    "acog_org": "https://www.acog.org/",
}

# Mirror these from chat_core.py so you never ingest what you'd reject
BLOCKED_EXTENSIONS = [
    ".pdf", ".ppsx", ".pptx", ".ppt",
    ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".bmp", ".ico",
    ".mp4", ".mp3", ".wav", ".avi",
    ".zip", ".tar", ".gz",
    ".doc", ".xls", ".xlsx",
]

BLOCKED_URL_SEGMENTS = [
    "/our-stories/", "/advocacy/", "/store/",
    "/giving/programs/quality-and-safety/resources",
    "/-/media/project/acog/acogorg/files/",
    "/-/media/project/acog/acogorg/images/",
    "/social-media/toolkits/",
    "/images/store/",
]

DOMAIN_TERMS = {
    "preeclampsia", "pre-eclampsia", "eclampsia", "hellp",
    "hypertension", "hypertensive", "blood pressure",
    "pregnancy", "pregnant", "prenatal", "antenatal",
    "postpartum", "postnatal", "after delivery",
    "gestational", "delivery", "labor", "labour",
    "proteinuria", "protein", "urine",
    "edema", "swelling", "seizure", "seizures",
    "magnesium", "placenta", "placental",
    "fetal", "fetus", "baby",
    "headache", "vision", "epigastric",
    "liver", "platelet", "creatinine",
    "antihypertensive", "labetalol", "nifedipine",
    "aspirin", "prophylaxis",
    "cesarean", "caesarean", "c-section",
    "induction", "trimester",
}

MIN_DOC_LENGTH = 80
MIN_DOMAIN_TERMS = 1
MAX_WEIRD_CHAR_RATIO = 0.08
MAX_NULL_BYTES = 5


# ---------------- HELPERS ----------------

def to_url(path: Path) -> str:
    p = str(path).replace("\\", "/")
    if "acog_womens_health" in p.lower():
        rel = p.split("scraped_final_acog_womens_health")[-1]
        rel = re.sub(r"\.txt$", "", rel)

        # 🔥 FIX: remove duplicate prefix
        rel = rel.lstrip("/")
        if rel.startswith("womens-health/"):
            rel = rel[len("womens-health/"):]

        return urljoin(BASE_URLS["acog_womens_health"], rel)
    if "acog_org" in p.lower():
        rel = p.split("scraped_final_www_acog_org")[-1]
        rel = re.sub(r"\.txt$", "", rel)
        return urljoin(BASE_URLS["acog_org"], rel.lstrip("/"))
    rel = p.split("scraped_final_www_preeclampsia_org")[-1]
    rel = re.sub(r"\.txt$", "", rel)
    return urljoin(BASE_URLS["preeclampsia_org"], rel.lstrip("/"))


def is_binary_content(text: str) -> tuple[bool, str]:
    """Check if text content is actually binary/corrupted data."""
    if not text:
        return True, "empty"

    sample = text[:500]

    null_count = sample.count("\x00")
    if null_count > MAX_NULL_BYTES:
        return True, f"null_bytes({null_count})"

    weird_count = sum(1 for ch in sample if ord(ch) < 9 or ord(ch) > 126)
    weird_ratio = weird_count / max(1, len(sample))
    if weird_ratio > MAX_WEIRD_CHAR_RATIO:
        return True, f"binary({weird_ratio:.0%}_weird_chars)"

    return False, ""


def has_blocked_source(url: str) -> tuple[bool, str]:
    """Check URL against blocked extensions and segments."""
    url_lower = url.lower()
    for ext in BLOCKED_EXTENSIONS:
        if ext in url_lower:
            return True, f"blocked_ext({ext})"
    for seg in BLOCKED_URL_SEGMENTS:
        if seg in url_lower:
            return True, f"blocked_url({seg[:40]})"
    return False, ""


def is_domain_relevant(text: str) -> bool:
    """Check if text has minimum domain term overlap."""
    text_lower = text.lower()
    hits = sum(1 for term in DOMAIN_TERMS if term in text_lower)
    return hits >= MIN_DOMAIN_TERMS


def load_docs():
    docs = []
    stats = {"total_files": 0, "skipped_short": 0, "skipped_binary": 0,
             "skipped_blocked": 0, "skipped_offtopic": 0, "accepted": 0}

    for base in SCRAPED_DIRS:
        if not base.exists():
            print(f"  [WARN] Directory not found: {base}")
            continue
        for f in base.rglob("*.txt"):
            stats["total_files"] += 1
            text = f.read_text(errors="ignore").strip()

            # 1. Length gate
            if len(text) < MIN_DOC_LENGTH:
                stats["skipped_short"] += 1
                continue

            # 2. Binary/corruption gate
            is_bin, bin_reason = is_binary_content(text)
            if is_bin:
                stats["skipped_binary"] += 1
                continue

            # 3. URL gate — don't embed what the pipeline will reject
            url = to_url(f)
            is_blocked, block_reason = has_blocked_source(url)
            if is_blocked:
                stats["skipped_blocked"] += 1
                continue

            # 4. Domain relevance gate
            if not is_domain_relevant(text):
                stats["skipped_offtopic"] += 1
                continue

            stats["accepted"] += 1
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": url, "doc_type": "html", "file_name": f.name}
                )
            )

    return docs, stats


# ---------------- MAIN ----------------

def main():
    start = time.time()

    print("=" * 60)
    print("  INGEST PIPELINE")
    print("=" * 60)

    print(f"\nSource directories:")
    for d in SCRAPED_DIRS:
        exists = "✓" if d.exists() else "✗ NOT FOUND"
        print(f"  {exists}  {d}")

    docs, stats = load_docs()

    print(f"\n-- File Filtering Stats --")
    print(f"  Total files scanned : {stats['total_files']}")
    print(f"  Skipped (too short) : {stats['skipped_short']}")
    print(f"  Skipped (binary)    : {stats['skipped_binary']}")
    print(f"  Skipped (blocked)   : {stats['skipped_blocked']}")
    print(f"  Skipped (off-topic) : {stats['skipped_offtopic']}")
    print(f"  Accepted            : {stats['accepted']}")

    if not docs:
        print("\n[ERROR] No documents passed filtering. Check your scraped directories.")
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)
    print(f"\n  Chunks created: {len(chunks)}")

    # Post-split quality pass — catch chunks that became too short after splitting
    good_chunks = []
    dropped = 0
    for c in chunks:
        if len(c.page_content.strip()) < MIN_DOC_LENGTH:
            dropped += 1
            continue
        # Re-check binary in case split landed on a bad boundary
        is_bin, _ = is_binary_content(c.page_content)
        if is_bin:
            dropped += 1
            continue
        good_chunks.append(c)

    print(f"  Chunks after post-split filter: {len(good_chunks)} ({dropped} dropped)")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    Chroma.from_documents(
        good_chunks,
        embedding=embeddings,
        persist_directory=DB_DIR,
    )

    elapsed = (time.time() - start) / 60
    print(f"\n  Vector DB saved to: {DB_DIR}")
    print(f"  Total chunks in DB: {len(good_chunks)}")
    print(f"  Done in {elapsed:.2f} min")
    print("=" * 60)


if __name__ == "__main__":
    main()