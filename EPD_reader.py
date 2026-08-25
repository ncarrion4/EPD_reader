"""
EPD_reader.py
============

Extracteur robuste d'indicateurs ACV depuis des EPD PDF.

Indicateurs extraits :
    GWP_tot
    EPR
    EPNR

Le programme gère :

    1. tableaux PDF natifs
    2. tableaux PDF dont les cellules sont des images
    3. OCR Tesseract
    4. détection géométrique des colonnes
    5. notation scientifique
    6. virgules / points décimaux
    7. modules A1-A3, A1, A2, A3, A4, A5,
       B1-B7, C1-C4 et D
    8. scénarios C/R, C/I, C/L
    9. déduplication
   10. conversion MJ -> kWh pour EPR/EPNR

Usage :

    python EPD_reader.py EPD

ou :

    python EPD_reader.py mon_epd.pdf

ou :

    python EPD_reader.py EPD --out output/resultats.csv

Dépendances :

    pip install pymupdf pdfplumber pandas matplotlib pillow pytesseract
"""

# ============================================================
# IMPORTS
# ============================================================

import argparse
import os
import re
import shutil
import unicodedata
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

# matplotlib is only needed for the final charts. Importing it at module
# level adds noticeable startup time to *every* run, including ones that
# process a single small PDF, so it's imported lazily inside
# plot_indicators() instead.

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf

import pdfplumber

try:
    import pytesseract
    from PIL import Image

    OCR_AVAILABLE = True

except ImportError:
    OCR_AVAILABLE = False


# Tesseract can spawn its own internal thread pool per call (via OpenMP).
# When PDFs are processed in parallel (--jobs > 1) we already get
# parallelism at the process level, so letting every worker's Tesseract
# calls *also* multithread internally just causes CPU contention instead
# of a speedup. Force 1 thread per Tesseract call; --jobs controls the
# real parallelism.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")


# ============================================================
# CONFIGURATION
# ============================================================

MJ_TO_KWH = 1 / 3.6

TARGET_INDICATORS = [
    "GWP_tot",
    "EPR",
    "EPNR",
]

ENERGY_INDICATORS = {
    "EPR",
    "EPNR",
}

PHASE_ORDER = [
    "A1","A2","A3","A1-A3","A4","A5",
    "B1","B2","B3","B4","B5","B6","B7",
    "C1","C2","C3","C4","D","D/1","D/2","D/3","TOTAL",
]


# ============================================================
# OCR CONFIGURATION
# ============================================================

# Reference DPI that every pixel-based tolerance in this file was tuned
# against (line grouping, column matching, etc.). If a page is actually
# rendered at a different DPI (see OCR_DPI_STAGES), those tolerances are
# scaled proportionally with scale_for_dpi().
OCR_DPI_REFERENCE = 400

# Rendering + Tesseract are the slow part of this whole script. Pages are
# tried at the lowest DPI first; a page is only re-rendered and re-OCR'd
# at a higher DPI if the cheaper pass didn't find a usable phase header /
# indicator values. Most clean, native-resolution EPDs succeed at 300 DPI,
# which is noticeably faster than always rendering at 400+.
OCR_DPI_STAGES = [
    300,
    450,
]

# Kept as an alias for backward compatibility with anything referencing
# the old single-DPI constant.
OCR_DPI = OCR_DPI_REFERENCE

# Pages contenant typiquement les résultats ACV.
ENVIRONMENTAL_KEYWORDS = [
    "environmental information",
    "potential environmental impact",
    "use of resources",
    "environmental impact",
    "lca results",
    "life cycle assessment",
    "results per functional",
    "results per declared",
    "environmental profile",
    "impact category",
    "resource use",
    "impact assessment",
]

OCR_PSM_MODES = [
    6,
    11,
]

# A page whose embedded raster images cover at least this fraction of the
# page area is treated as a potential "table-as-image" page and queued
# for OCR, even when no environmental keyword appears anywhere in its
# native text layer. This is what lets the tool read a results table that
# was inserted as a picture (screenshot, scan, exported chart) instead of
# real PDF text/vector table - the previous version only OCR'd pages
# whose *native text* already looked environmental, so a page where the
# whole table (including its headers) was a picture was silently skipped.
IMAGE_AREA_THRESHOLD = 0.12

# Once an OCR attempt has found at least this many (indicator, phase,
# value) records, it's considered good enough and cheaper/slower
# DPI+PSM combinations are skipped for that page.
OCR_GOOD_ENOUGH_RECORDS = len(TARGET_INDICATORS)


def scale_for_dpi(value, dpi):
    """
    Scale a pixel-based tolerance that was tuned at OCR_DPI_REFERENCE to
    whatever DPI a page is actually being rendered at.
    """

    return max(
        1,
        round(
            value * dpi / OCR_DPI_REFERENCE
        )
    )


# ============================================================
# TEXT NORMALISATION
# ============================================================

def normalize_text(value):

    if value is None:
        return ""

    text = str(value)

    text = text.replace("\n", " ")
    text = text.replace("\r", " ")
    text = text.replace("\t", " ")

    text = text.replace("₂", "2")
    text = text.replace("₃", "3")
    text = text.replace("₄", "4")

    text = unicodedata.normalize(
        "NFKD",
        text
    )

    text = "".join(
        c for c in text
        if not unicodedata.combining(c)
    )

    text = text.replace("–", "-")
    text = text.replace("—", "-")
    text = text.replace("−", "-")

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip().lower()


def clean_cell(value):

    if value is None:
        return ""

    return re.sub(
        r"\s+",
        " ",
        str(value)
    ).strip()


# ============================================================
# INDICATOR ALIASES
# ============================================================

INDICATOR_ALIASES = {

    "GWP_tot": [

        "gwp-total",
        "gwp total",
        "gwp_tot",
        "gwp-tot",
        "gwp tot",

        "gwp total (kg co2 eq.)",
        "gwp-total (kg co2 eq.)",

        "global warming potential",
        "global warming",

        "climate change",

        "potential de rechauffement climatique",
        "potentiel de rechauffement climatique",

        "changement climatique",

        "prg",
        "ges",

        # OCR variations
        "gwp total",
        "gwp-total",
        "gwp tot",
        "gwp (gesamt)",
        "gwp gesamt",
        "réchauffement climatique",
        "rechauffement climatique",
    ],

    "EPR": [

        "epr",
        "pert",

        "total renewable primary energy",

        "total use of renewable primary energy",

        "renewable primary energy",

        "use of renewable primary energy",

        "use of renewable primary energy resources",

        "energie primaire renouvelable",

        "énergie primaire renouvelable",

        "primary energy renewable",

        "Renewable (total) (PERT)",
        "utilisation de l energie primaire renouvelable",
        "utilisation totale de l energie primaire renouvelable",
        "utilisation totale des ressources d'énergie primaire renouvelables",
        "utilisation totale des ressources d energie primaire renouvelables",
        "utilisation totale de l'energie primaire renouvelable",
        "utilisation totale de l energie primaire renouvelable",
        "total renewable primary energy",
    ],

    "EPNR": [

        "epnr",
        "penrt",

        "total non-renewable primary energy",

        "total use of non-renewable primary energy",

        "non-renewable primary energy",

        "use of non-renewable primary energy",

        "use of non-renewable primary energy resources",

        "energie primaire non renouvelable",

        "énergie primaire non renouvelable",

        "primary energy non-renewable",

        "Non-renewable (total) (PENRT)",
        "utilisation totale des ressources d energie primaire non renouvelables",
        "utilisation totale des ressources d energie primaire non renouvelable",
        "utilisation de l energie primaire non renouvelable",


    ],
}


# ============================================================
# PHASE DETECTION
# ============================================================

PHASE_PATTERN = re.compile(
    r"""
    ^
    (
        TOTAL
        |
        A1\\s*[-–]\\s*A3
        |
        A[1-5]
        |
        B[1-7]
        |
        C[1-4]
        |
        D(?:[1-9])?
    )
    (?:\\s*/\\s*([A-Z0-9]+))?
    $
    """,
    re.IGNORECASE | re.VERBOSE
)


def normalize_phase(value):
    text = normalize_text(value)
    if not text:
        return None
    text = text.replace(" ", "")
    match = PHASE_PATTERN.match(text)
    if not match:
        return None
    base = match.group(1).upper()
    scenario = match.group(2)
    if re.match(r"^A1[-–]?A3$", base):
        base = "A1-A3"
    if re.match(r"^D[1-9]$", base):
        return f"D/{base[1:]}"
    if scenario:
        return f"{base}/{scenario.upper()}"
    return base

def is_phase(value):

    return normalize_phase(value) is not None


# ============================================================
# NUMBER PARSING
# ============================================================

NUMBER_PATTERN = re.compile(
    r"""
    [-+]?
    (?:
        \d+(?:[.,]\d*)?
        |
        [.,]\d+
    )
    (?:[eE][-+]?\d+)?
    """,
    re.VERBOSE
)


NOT_DECLARED = {
    "",
    "-",
    "–",
    "—",
    "nd",
    "n.d.",
    "n/a",
    "na",
    "mnd",
    "mna",
    "not declared",
    "not applicable",
    "none",
}


def parse_number(value):

    if value is None:
        return None

    text = str(value).strip()

    if not text:
        return None

    normalized = normalize_text(
        text
    )

    if normalized in NOT_DECLARED:
        return None

    if normalized.startswith("<"):
        return None

    if normalized.startswith(">"):
        return None

    # Supprimer espaces
    text = text.replace(
        "\u00a0",
        ""
    )

    text = text.replace(
        " ",
        ""
    )

    # ========================================================
    # VIRGULE DECIMALE
    # ========================================================

    if "," in text and "." not in text:

        text = text.replace(
            ",",
            "."
        )

    # ========================================================
    # 1.234,56
    # ========================================================

    elif "," in text and "." in text:

        if text.rfind(",") > text.rfind("."):

            text = text.replace(
                ".",
                ""
            )

            text = text.replace(
                ",",
                "."
            )

        else:

            text = text.replace(
                ",",
                ""
            )

    match = NUMBER_PATTERN.search(
        text
    )

    if not match:
        return None

    token = match.group(0)

    try:

        return float(
            token
        )

    except ValueError:

        return None


# ============================================================
# UNIT DETECTION
# ============================================================

def detect_unit(row, indicator):

    text = normalize_text(
        " ".join(row)
    )

    if indicator == "GWP_tot":

        if (
            "kg co2" in text
            or "kgco2" in text
            or "kg co2 eq" in text
            or "kgco2eq" in text
        ):

            return "kg CO2 eq."

    if indicator in ENERGY_INDICATORS:

        if "mj" in text:
            return "MJ"

        if "kwh" in text:
            return "kWh"

    return None


# ============================================================
# INDICATOR DETECTION
# ============================================================

def detect_indicator(cell):
    text = normalize_text(cell)
    if not text or len(text) > 220:
        return None

    # Exclude GWP subcategories.
    excluded_gwp = (
        "gwp fossil", "gwp-fossil", "gwp biogenic", "gwp-biogenic",
        "gwp luluc", "gwp-luluc", "gwp ghg",
        "rechauffement climatique - combustibles fossiles",
        "rechauffement climatique - biogenique",
        "rechauffement climatique - occupation des sols",
        "gwp-fossil", "gwp-biogenic", "gwp-luluc",
    )
    if any(x in text for x in excluded_gwp):
        return None

    # Do not match an unfinished row such as "Réchauffement climatique –".
    if text.endswith("-") and (
        text.startswith("rechauffement climatique")
        or text.startswith("gwp")
    ):
        return None

    # GWP-total: explicit total wording only.
    gwp_patterns = [
        "gwp-total", "gwp total", "gwp (gesamt)", "gwp gesamt",
        "global warming potential", "potential de rechauffement climatique",
        "potentiel de rechauffement climatique",
        "rechauffement climatique", "changement climatique",
        "prg",
    ]
    if any(p in text for p in gwp_patterns):
        # Do not let a generic "global warming" mention inside a paragraph
        # become a result row.
        return "GWP_tot"

    # EPR: only exact PERT or explicit "total renewable primary energy".
    epr_patterns = [
        "pert",
        "renewable (total) (pert)",
        "total renewable primary energy",
        "total use of renewable primary energy",
        "utilisation totale des ressources d'energie primaire renouvelables",
        "utilisation totale de l'energie primaire renouvelable",
    ]
    if any(p in text for p in epr_patterns):
        return "EPR"

    # EPNR: only exact PENRT or explicit "total non-renewable primary energy".
    epnr_patterns = [
        "penrt",
        "non-renewable (total) (penrt)",
        "total non-renewable primary energy",
        "total use of non-renewable primary energy",
        "utilisation totale des ressources d'energie primaire non renouvelables",
        "utilisation totale de l'energie primaire non renouvelable",
    ]
    if any(p in text for p in epnr_patterns):
        return "EPNR"

    return None


# ============================================================
# PDF TABLE EXTRACTION


# ============================================================

def extract_pdf_tables(pdf_path):

    tables = []

    with pdfplumber.open(
        pdf_path
    ) as pdf:

        for page_number, page in enumerate(
            pdf.pages,
            start=1
        ):

            page_tables = []

            try:

                page_tables = (
                    page.extract_tables()
                )

            except Exception:

                page_tables = []

            if not page_tables:

                try:

                    page_tables = (
                        page.extract_tables(
                            {
                                "vertical_strategy": "lines",
                                "horizontal_strategy": "lines",
                                "intersection_tolerance": 5,
                                "snap_tolerance": 3,
                                "join_tolerance": 3,
                            }
                        )
                    )

                except Exception:

                    page_tables = []

            for table in page_tables:

                if not table:
                    continue

                cleaned = []

                for row in table:

                    if not row:
                        continue

                    cleaned_row = [
                        clean_cell(cell)
                        for cell in row
                    ]

                    if any(cleaned_row):

                        cleaned.append(
                            cleaned_row
                        )

                if cleaned:

                    tables.append(
                        {
                            "page": page_number,
                            "rows": cleaned,
                        }
                    )

    return tables


# ============================================================
# FIND PHASE HEADER
# ============================================================

def find_best_phase_header(rows):

    best_index = None
    best_map = {}

    for row_index, row in enumerate(rows):

        current = {}

        for column_index, cell in enumerate(row):

            phase = normalize_phase(
                cell
            )

            if phase:

                current[
                    column_index
                ] = phase

        if len(current) >= 2:

            if len(current) > len(best_map):

                best_index = row_index
                best_map = current

    return best_index, best_map


# ============================================================
# INDICATOR ROW DETECTION
# ============================================================

def find_indicator_in_row(row):

    for column_index, cell in enumerate(row):

        indicator = detect_indicator(
            cell
        )

        if indicator:

            return (
                indicator,
                column_index
            )

    return (
        None,
        None
    )


# ============================================================
# CORE TABLE EXTRACTION
# ============================================================

def extract_environmental_table(
    table,
    source_file
):

    rows = table["rows"]
    page = table["page"]

    if not rows:
        return []

    header_index, phase_map = (
        find_best_phase_header(
            rows
        )
    )

    if header_index is None:
        return []

    records = []

    for row_index in range(
        header_index + 1,
        len(rows)
    ):

        row = rows[row_index]

        if not row:
            continue

        indicator, indicator_col = (
            find_indicator_in_row(
                row
            )
        )

        if indicator is None:
            continue

        unit = detect_unit(
            row,
            indicator
        )

        for column_index, phase in phase_map.items():

            if column_index >= len(row):
                continue

            cell = row[column_index]

            value = parse_number(
                cell
            )

            if value is None:
                continue

            records.append(
                {
                    "source_file": source_file,
                    "indicator": indicator,
                    "phase": phase,
                    "value": value,
                    "unit": unit,
                    "page": page,
                    "method": "table",
                    "confidence": 0.99,
                    "raw_text": " | ".join(row),
                }
            )

    return records


# ============================================================
# PAGE TEXT
# ============================================================

def extract_native_pages(pdf_path):

    pages = []

    with pymupdf.open(
        pdf_path
    ) as document:

        for page_number, page in enumerate(
            document,
            start=1
        ):

            text = page.get_text(
                "text"
            ) or ""

            image_ratio = page_image_area_ratio(
                page
            )

            pages.append(
                {
                    "page": page_number,
                    "text": text,
                    "image_ratio": image_ratio,
                }
            )

    return pages


# ============================================================
# IMAGE DETECTION (TABLES RENDERED AS IMAGES)
# ============================================================

def page_image_area_ratio(page):
    """
    Fraction (0-1) of the page area covered by embedded raster images.

    A high ratio is a strong signal that some or all of the page -
    possibly including a results table - was inserted as a picture
    (screenshot, scan, exported chart) rather than as real PDF
    text/vector content, and therefore won't have any native text to
    match against ENVIRONMENTAL_KEYWORDS.
    """

    try:
        page_area = abs(
            page.rect.width * page.rect.height
        )
    except Exception:
        return 0.0

    if not page_area:
        return 0.0

    try:
        image_infos = page.get_image_info(
            xrefs=False
        )
    except Exception:
        image_infos = []

    total_area = 0.0

    for info in image_infos:

        bbox = info.get("bbox")

        if not bbox:
            continue

        x0, y0, x1, y1 = bbox

        total_area += abs(
            (x1 - x0) * (y1 - y0)
        )

    return min(
        total_area / page_area,
        1.0
    )


# ============================================================
# DETECT ENVIRONMENTAL PAGES
# ============================================================

def page_is_environmental(
    text
):

    normalized = normalize_text(
        text
    )

    # --------------------------------------------------------
    # Direct keyword detection
    # --------------------------------------------------------

    for keyword in ENVIRONMENTAL_KEYWORDS:

        if normalize_text(keyword) in normalized:

            return True

    # --------------------------------------------------------
    # Presence of indicators + phases
    # --------------------------------------------------------

    has_gwp = (
        "gwp" in normalized
        or "global warming" in normalized
        or "climate change" in normalized
        or "prg" in normalized
    )

    has_energy = (
        "pert" in normalized
        or "penrt" in normalized
        or "primary energy" in normalized
        or "energie primaire" in normalized
    )

    phase_count = len(
        re.findall(
            r"\b(?:A1|A2|A3|A4|A5|B1|B2|B3|B4|B5|B6|B7|C1|C2|C3|C4|D)\b",
            normalized,
            re.IGNORECASE
        )
    )

    if (
        (has_gwp or has_energy)
        and phase_count >= 2
    ):

        return True

    return False


def page_is_ocr_candidate(
    page_data
):
    """
    Decide whether a page should go through OCR.

    A page qualifies if either:
      - its native text layer contains environmental/LCA keywords
        (page_is_environmental), or
      - a large fraction of the page is covered by embedded raster
        images (IMAGE_AREA_THRESHOLD) - the signature of a table that
        was inserted as a picture and therefore carries no matching
        native text at all.
    """

    text = page_data.get(
        "text",
        ""
    )

    image_ratio = page_data.get(
        "image_ratio",
        0.0
    )

    if page_is_environmental(
        text
    ):

        return True

    if image_ratio >= IMAGE_AREA_THRESHOLD:

        return True

    return False


# ============================================================
# OCR WORD EXTRACTION
# ============================================================

def render_page_image(
    pdf_path,
    page_number,
    dpi
):
    """
    Rasterize a single PDF page to a PIL image at the given DPI.

    Rendering is the expensive part of this pipeline (opening the PDF,
    building a pixmap, converting to a PIL image). Callers should render
    once per (page, dpi) and reuse the resulting image across every PSM
    attempt at that resolution, rather than re-rendering for each one.
    """

    with pymupdf.open(
        pdf_path
    ) as document:

        page = document[
            page_number - 1
        ]

        matrix = pymupdf.Matrix(
            dpi / 72,
            dpi / 72
        )

        pix = page.get_pixmap(
            matrix=matrix,
            alpha=False
        )

        image = Image.frombytes(
            "RGB",
            [
                pix.width,
                pix.height
            ],
            pix.samples
        )

    return image


def ocr_words_from_image(
    image,
    psm=6
):

    if (
        not OCR_AVAILABLE
        or not TESSERACT_PATH
    ):

        return []

    try:

        data = pytesseract.image_to_data(
            image,
            config=f"--psm {psm}",
            output_type=pytesseract.Output.DICT
        )

        words = []

        for i in range(
            len(data["text"])
        ):

            text = (
                data["text"][i]
                or ""
            ).strip()

            if not text:
                continue

            try:

                confidence = float(
                    data["conf"][i]
                )

            except Exception:

                confidence = -1

            if confidence < 0:
                continue

            words.append(
                {
                    "text": text,
                    "left": float(
                        data["left"][i]
                    ),
                    "top": float(
                        data["top"][i]
                    ),
                    "width": float(
                        data["width"][i]
                    ),
                    "height": float(
                        data["height"][i]
                    ),
                    "conf": confidence,
                    "block": data["block_num"][i],
                    "par": data["par_num"][i],
                    "line": data["line_num"][i],
                }
            )

        return words

    except Exception as exc:

        print(
            f"      [OCR warning] {exc}"
        )

        return []


# ============================================================
# OCR LINE RECONSTRUCTION
# ============================================================

def group_ocr_words_into_lines(
    words,
    y_tolerance=15
):

    if not words:
        return []

    words = sorted(
        words,
        key=lambda x: (
            x["top"],
            x["left"]
        )
    )

    lines = []

    for word in words:

        placed = False

        center_y = (
            word["top"]
            + word["height"] / 2
        )

        for line in lines:

            line_center = sum(
                w["top"] + w["height"] / 2
                for w in line
            ) / len(line)

            if abs(
                center_y - line_center
            ) <= y_tolerance:

                line.append(
                    word
                )

                placed = True
                break

        if not placed:

            lines.append(
                [word]
            )

    for line in lines:

        line.sort(
            key=lambda x: x["left"]
        )

    lines.sort(
        key=lambda line: min(
            w["top"]
            for w in line
        )
    )

    return lines


# ============================================================
# OCR LINE TEXT
# ============================================================

def ocr_line_text(
    line
):

    return " ".join(
        w["text"]
        for w in line
    )


# ============================================================
# OCR PHASE DETECTION
# ============================================================

OCR_PHASE_RE = re.compile(
    r"""
    ^
    (
        A1[- ]?A3
        |
        A[1-5]
        |
        B[1-7]
        |
        C[1-4]
        |
        D
    )
    (?:[/ ]([RIL]))?
    $
    """,
    re.IGNORECASE | re.VERBOSE
)


def detect_ocr_phase(
    text
):

    normalized = normalize_text(
        text
    )

    normalized = normalized.replace(
        " ",
        ""
    )

    # OCR mistakes commonly encountered
    replacements = {
        "al": "a1",
        "aI": "a1",
        "cl": "c1",
        "cI": "c1",
    }

    for old, new in replacements.items():

        if normalized == old:

            normalized = new

    return normalize_phase(
        normalized
    )


# ============================================================
# OCR INDICATOR DETECTION
# ============================================================

def detect_ocr_indicator(
    line_text
):

    normalized = normalize_text(
        line_text
    )

    # --------------------------------------------------------
    # GWP
    # --------------------------------------------------------

    if (
        "gwp-total" in normalized
        or "gwp total" in normalized
        or "gwp_tot" in normalized
        or "gwp-tot" in normalized
        or "global warming potential" in normalized
        or "climate change" in normalized
        or "potential de rechauffement" in normalized
        or "prg" in normalized
    ):

        return "GWP_tot"

    # --------------------------------------------------------
    # PERT / EPR
    # --------------------------------------------------------

    if (
        "pert" in normalized
        or "total renewable primary energy" in normalized
        or "renewable primary energy" in normalized
    ):

        return "EPR"

    # --------------------------------------------------------
    # PENRT / EPNR
    # --------------------------------------------------------

    if (
        "penrt" in normalized
        or "total non-renewable primary energy" in normalized
        or "non-renewable primary energy" in normalized
    ):

        return "EPNR"

    return None


# ============================================================
# OCR NUMBER WORD
# ============================================================

def is_numeric_word(
    text
):

    if not text:
        return False

    normalized = normalize_text(
        text
    )

    # OCR can produce isolated punctuation.
    normalized = normalized.strip(
        "|:;()[]{}"
    )

    return (
        parse_number(normalized)
        is not None
    )


# ============================================================
# OCR PHASE HEADER
# ============================================================

def find_ocr_phase_columns(
    lines,
    dpi=OCR_DPI_REFERENCE
):

    dedup_tolerance = scale_for_dpi(
        20,
        dpi
    )

    phase_columns = []

    # --------------------------------------------------------
    # Search every line.
    # The environmental table can have the header broken
    # across multiple OCR lines.
    # --------------------------------------------------------

    for line in lines:

        for word in line:

            phase = detect_ocr_phase(
                word["text"]
            )

            if phase:

                center_x = (
                    word["left"]
                    + word["width"] / 2
                )

                center_y = (
                    word["top"]
                    + word["height"] / 2
                )

                phase_columns.append(
                    {
                        "phase": phase,
                        "x": center_x,
                        "y": center_y,
                        "word": word["text"],
                    }
                )

    # --------------------------------------------------------
    # Remove duplicates.
    # --------------------------------------------------------

    unique = []

    for item in phase_columns:

        duplicate = False

        for existing in unique:

            if (
                existing["phase"]
                == item["phase"]
                and abs(
                    existing["x"]
                    - item["x"]
                ) < dedup_tolerance
            ):

                duplicate = True
                break

        if not duplicate:

            unique.append(
                item
            )

    # --------------------------------------------------------
    # Environmental tables generally need several phases.
    # --------------------------------------------------------

    if len(unique) < 2:

        return []

    # Sort by horizontal position.
    unique.sort(
        key=lambda x: x["x"]
    )

    return unique


# ============================================================
# FIND NUMBERS NEAR X POSITION
# ============================================================

def find_number_near_x(
    line,
    target_x,
    tolerance=55
):

    candidates = []

    for word in line:

        if not is_numeric_word(
            word["text"]
        ):

            continue

        center_x = (
            word["left"]
            + word["width"] / 2
        )

        distance = abs(
            center_x
            - target_x
        )

        if distance <= tolerance:

            candidates.append(
                (
                    distance,
                    word
                )
            )

    if not candidates:

        return None

    candidates.sort(
        key=lambda x: x[0]
    )

    return candidates[0][1]


# ============================================================
# OCR TABLE EXTRACTION
# ============================================================

def extract_ocr_environmental_table(
    pdf_path,
    page_number,
    source_file
):

    best_records = []

    # ------------------------------------------------------------
    # DPI is tried cheapest first. Each DPI stage is rendered once
    # and that single image is reused across every PSM mode, since
    # the raster itself doesn't change between PSM attempts - only
    # how Tesseract segments it. The old version re-rendered the
    # whole page from scratch for every PSM mode even though the
    # DPI never changed, which doubled render time for no reason.
    # ------------------------------------------------------------

    for dpi in OCR_DPI_STAGES:

        try:

            image = render_page_image(
                pdf_path,
                page_number,
                dpi
            )

        except Exception as exc:

            print(
                f"      [OCR warning] "
                f"page {page_number}, "
                f"DPI {dpi}: {exc}"
            )

            continue

        for psm in OCR_PSM_MODES:

            words = ocr_words_from_image(
                image,
                psm=psm
            )

            if not words:

                continue

            lines = group_ocr_words_into_lines(
                words,
                y_tolerance=scale_for_dpi(
                    15,
                    dpi
                )
            )

            if not lines:

                continue

            phase_columns = (
                find_ocr_phase_columns(
                    lines,
                    dpi=dpi
                )
            )

            if len(phase_columns) < 2:

                continue

            print(
                f"      [OCR] page {page_number}, "
                f"DPI {dpi}, PSM {psm}: "
                f"{len(phase_columns)} phase columns"
            )

            # ----------------------------------------------------
            # Search for indicator rows.
            # ----------------------------------------------------

            records = []

            for line in lines:

                line_text = ocr_line_text(
                    line
                )

                indicator = detect_ocr_indicator(
                    line_text
                )

                if indicator is None:
                    continue

                # ------------------------------------------------
                # Ignore lines where the indicator is mentioned
                # inside a paragraph.
                # ------------------------------------------------

                if len(line_text) > 180:

                    continue

                # ------------------------------------------------
                # Unit
                # ------------------------------------------------

                unit = None

                normalized_line = normalize_text(
                    line_text
                )

                if indicator == "GWP_tot":

                    if "kg" in normalized_line:
                        unit = "kg CO2 eq."

                elif indicator in ENERGY_INDICATORS:

                    if "mj" in normalized_line:
                        unit = "MJ"

                    elif "kwh" in normalized_line:
                        unit = "kWh"

                # ------------------------------------------------
                # Locate values according to the phase columns.
                #
                # Preferred: if this row has exactly one numeric
                # token per phase column, assign them left-to-right
                # by position. This is far more robust than a fixed
                # pixel tolerance around each header's x - it still
                # works when numbers aren't perfectly centered under
                # their header, which is common on wide tables
                # (many phase columns spread across the page) where
                # small rendering/OCR offsets otherwise compound.
                #
                # Fallback: nearest-numeric-token-within-tolerance,
                # used when the count doesn't match (extra/missing
                # tokens from OCR noise, merged cells, etc.).
                # ------------------------------------------------

                numeric_words = [
                    w for w in line
                    if is_numeric_word(
                        w["text"]
                    )
                ]

                numeric_words.sort(
                    key=lambda w:
                    w["left"] + w["width"] / 2
                )

                if len(
                    numeric_words
                ) == len(
                    phase_columns
                ):

                    column_matches = list(
                        zip(
                            phase_columns,
                            numeric_words
                        )
                    )

                else:

                    column_matches = []

                    for phase_column in phase_columns:

                        number_word = find_number_near_x(
                            line,
                            phase_column["x"],
                            tolerance=scale_for_dpi(
                                70,
                                dpi
                            )
                        )

                        if number_word is None:

                            continue

                        column_matches.append(
                            (
                                phase_column,
                                number_word
                            )
                        )

                for phase_column, number_word in column_matches:

                    value = parse_number(
                        number_word["text"]
                    )

                    if value is None:

                        continue

                    records.append(
                        {
                            "source_file": source_file,
                            "indicator": indicator,
                            "phase": phase_column["phase"],
                            "value": value,
                            "unit": unit,
                            "page": page_number,
                            "method": "ocr",
                            "confidence": min(
                                0.90,
                                max(
                                    0.65,
                                    number_word["conf"] / 100
                                )
                            ),
                            "raw_text": line_text,
                        }
                    )

            # ----------------------------------------------------
            # Keep the OCR run which extracted the most values.
            # ----------------------------------------------------

            if len(records) > len(best_records):

                best_records = records

            # ----------------------------------------------------
            # Stop trying slower/higher-resolution combinations
            # once coverage is solid - most pages don't need them.
            # ----------------------------------------------------

            if len(best_records) >= OCR_GOOD_ENOUGH_RECORDS:

                return best_records

    return best_records


# ============================================================
# OCR PAGE FALLBACK
# ============================================================

def extract_ocr_from_pdf(
    pdf_path,
    pages=None
):

    source_file = Path(
        pdf_path
    ).stem

    records = []

    if pages is None:

        pages = extract_native_pages(
            pdf_path
        )

    for page_data in pages:

        page_number = page_data["page"]

        # ----------------------------------------------------
        # IMPORTANT:
        #
        # We don't only OCR pages whose native text already
        # looks environmental (keywords, "A1-A3", etc).
        #
        # Some EPDs have text on the page but the environmental
        # table itself is an image - and some have the *entire*
        # table (headers included) as a picture, with no
        # matching native text anywhere on the page. The latter
        # is caught by the image-area heuristic in
        # page_is_ocr_candidate: a page whose embedded images
        # cover a large share of the page is queued for OCR
        # even without any keyword match.
        # ----------------------------------------------------

        if not page_is_ocr_candidate(
            page_data
        ):

            continue

        reason = (
            "keywords"
            if page_is_environmental(
                page_data.get("text", "")
            )
            else "image-heavy page"
        )

        print(
            f"  [OCR candidate] page "
            f"{page_number} ({reason})"
        )

        page_records = (
            extract_ocr_environmental_table(
                pdf_path,
                page_number,
                source_file
            )
        )

        if page_records:

            print(
                f"      [OCR] "
                f"{len(page_records)} values extracted"
            )

            records.extend(
                page_records
            )

        else:

            print(
                f"      [OCR] no environmental "
                f"table values detected"
            )

    return records


# ============================================================
# TEXT FALLBACK
# ============================================================


# ============================================================
# ROBUST NATIVE ENVIRONMENTAL EXTRACTION
# ============================================================

TARGET_MODULE_SCHEMA_17 = [
    "A1-A3","A4","A5",
    "B1","B2","B3","B4","B5","B6","B7",
    "C1","C2","C3","C4","D"
]

TARGET_MODULE_SCHEMA_FRENCH_17 = [
    "A1","A2","A3","A4","A5",
    "B1","B2","B3","B4","B5","B6","B7",
    "C1","C2","C3","C4","D"
]

TARGET_MODULE_SCHEMA_15 = TARGET_MODULE_SCHEMA_17

TARGET_MODULE_SCHEMA_18 = [
    "A1","A2","A3","A1-A3","A4","A5",
    "B1","B2","B3","B4","B5","B6","B7",
    "C1","C2","C3","C4","D"
]

TARGET_MODULE_SCHEMA_20 = [
    "A1","A2","A3","A1-A3","A4","A5",
    "B1","B2","B3","B4","B5","B6","B7",
    "C1","C2","C3","C4","D/1","D/2","D/3"
]

CELL_TOKEN_RE = re.compile(
    r"^(?:[-+]?\d+(?:[.,]\d*)?(?:[eE][-+]?\d+)?|[-+]?[.,]\d+(?:[eE][-+]?\d+)?|MNR(?:--)?|MND(?:--)?|MB(?:--)?|ND|N/?A|[-–—])$",
    re.IGNORECASE
)

def _lines(text):
    return [ln.strip() for ln in (text or "").splitlines() if ln.strip()]

def _numeric_tokens(lines):
    out=[]
    for line in lines:
        # Ignore normal prose; only accept a standalone numeric line or
        # whitespace-separated numeric cells.
        for tok in line.replace("|"," ").split():
            tok=tok.strip(";,")
            if re.fullmatch(r"[-+]?\d+(?:[.,]\d*)?(?:[eE][-+]?\d+)?|[-+]?[.,]\d+(?:[eE][-+]?\d+)?", tok):
                out.append(tok)
    return out

def _cell_tokens(lines):
    out=[]
    for line in lines:
        stripped=line.strip()
        if CELL_TOKEN_RE.fullmatch(stripped):
            out.append(stripped)
            continue
        # A line containing several cells.
        parts=stripped.replace("|"," ").split()
        if len(parts)>1:
            for part in parts:
                part=part.strip(";,")
                if CELL_TOKEN_RE.fullmatch(part):
                    out.append(part)
    return out

def _page_table_schema(text):
    norm = normalize_text(text)

    # German/UPD environmental result/resource tables with D1-D3 scenarios.
    if (
        "deklaration der umweltparameter" in norm
        and "a1 a2 a3" in norm
        and "a1-a3" in norm
        and "a4" in norm and "a5" in norm
        and "c4" in norm
        and "d1" in norm and "d2" in norm and "d3" in norm
    ):
        return TARGET_MODULE_SCHEMA_20

    # German-style table with A1/A2/A3/A1-A3 and a single D.
    if (
        "deklaration der umweltparameter" in norm
        and "a1 a2 a3" in norm
        and "a1-a3" in norm
        and "a4" in norm and "a5" in norm
        and "c4" in norm
        and re.search(r"\bd\b", norm)
    ):
        return TARGET_MODULE_SCHEMA_18

    # French FDES / other detailed EN15804 result tables.
    detailed_markers = [
        "impacts environnementaux",
        "consommation des ressources",
        "resultats de l'analyse du cycle de vie",
        "résultats de l'analyse du cycle de vie",
        "environmental performance results",
        "life cycle impact assessment",
        "use of resources",
    ]
    if any(m in norm for m in detailed_markers):
        if "a1" in norm and "a4" in norm and "c4" in norm and re.search(r"\bd\b", norm):
            return TARGET_MODULE_SCHEMA_17

    return None

def _target_indicator_at(lines, i):
    """Detect an indicator beginning at line i, not merely somewhere later in a window."""
    first = normalize_text(lines[i]) if i < len(lines) else ""
    if not first:
        return None, 0

    prefixes = (
        "gwp", "global warming", "rechauffement climatique",
        "réchauffement climatique", "prg",
        "pert", "epr",
        "penrt", "epnr",
        "utilisation totale", "total renewable", "total non-renewable",
    )

    # Prevent a metadata/header line from becoming a false match just because
    # an indicator appears 3-5 lines later.
    if not any(first.startswith(p) or first == p for p in prefixes):
        return None, 0

    for width in range(1, 9):
        if i + width <= len(lines):
            joined = " ".join(lines[i:i + width])
            ind = detect_indicator(joined)
            if ind:
                return ind, width

    return None, 0



def _looks_like_any_indicator_text(text):
    t = normalize_text(text)
    if not t:
        return False
    return (
        t.startswith("utilisation de l'energie")
        or t.startswith("utilisation totale")
        or t.startswith("utilisation des ressources d'energie")
        or any(x in t for x in [
            "gwp", "gwp-", "global warming", "rechauffement climatique",
            "réchauffement climatique", "pert", "penrt",
            "total renewable primary energy",
            "total non-renewable primary energy",
            "renewable primary energy", "non-renewable primary energy",
            "energie primaire renouvelable", "energie primaire non renouvelable",
        ])
    )


def _header_schema_near(lines, row_index):
    lo=max(0,row_index-35); hi=min(len(lines),row_index+4)
    page_context=normalize_text(' '.join(lines))
    for k in range(lo,hi):
        window=normalize_text(' '.join(lines[k:min(len(lines),k+12)]))
        if ('a1 a2 a3' in window and 'a1-a3' in window and all(x in window for x in ['a4','a5','c4','d1','d2','d3'])):
            return TARGET_MODULE_SCHEMA_20
        if ('a1-a3' in window and 'a4' in window and 'a5' in window and 'c4' in window and not any(x in window for x in ['d1','d2','d3'])):
            return TARGET_MODULE_SCHEMA_17
        if ('a1 a2 a3' in window and 'a1-a3' in window and 'a4' in window and 'a5' in window and 'c4' in window and not any(x in window for x in ['d1','d2','d3'])):
            return TARGET_MODULE_SCHEMA_18
    if (('impacts environnementaux' in page_context or 'consommation des ressources' in page_context or 'resultats de l analyse du cycle de vie' in page_context)
        and 'a1-a3' not in page_context and all(x in page_context for x in ['a1','a2','a3','a4','a5','c4'])):
        return TARGET_MODULE_SCHEMA_FRENCH_17
    return None

def _local_table_schema(lines, row_index):
    return _header_schema_near(lines, row_index)


def _target_indicator_at(lines, i):
    first=normalize_text(lines[i]) if i < len(lines) else ''
    if not first: return None,0
    prefixes=(
        'gwp','global warming','rechauffement climatique','réchauffement climatique','prg','ges',
        'pert','epr','penrt','epnr',
        'utilisation de l energie',
        'utilisation totale des',
        'utilisation totale des ressources d energie primaire non renouvelables',
        'utilisation totale des ressources d energie primaire non renouvelable',
        'utilisation totale des ressources',
        'utilisation de l energie primaire non renouvelable',
        'energie primaire renouvelable','énergie primaire renouvelable',
        'energie primaire non renouvelable','énergie primaire non renouvelable',
        'total renewable','total non-renewable',
    )
    if not any(first.startswith(p) for p in prefixes): return None,0
    for width in range(1,9):
        if i+width<=len(lines):
            ind=detect_indicator(' '.join(lines[i:i+width]))
            if ind: return ind,width
    return None,0


def _looks_like_any_indicator_text(text):
    t=normalize_text(text)
    return bool(t) and _target_indicator_at([t],0)[0] is not None


def _document_schema_hint(pages):
    """Infer the main result-table family for continuation pages."""
    joined=normalize_text(' '.join(p.get('text','') for p in pages))
    # French FDES: the detailed result header contains A1/A2/A3 as separate columns.
    if (('impacts environnementaux' in joined or 'consommation des ressources' in joined)
        and 'a1 extraction des matieres premieres' in joined
        and 'a2 transport' in joined and 'a3 fabrication' in joined
        and 'c4 elimination' in joined):
        return TARGET_MODULE_SCHEMA_FRENCH_17
    # German ClayTec-style tables: A1/A2/A3 + consolidated A1-A3 + D1/D2/D3.
    if ('deklaration der umweltparameter' in joined and 'a1 a2 a3' in joined
        and 'a1-a3' in joined and all(x in joined for x in ['d1','d2','d3'])):
        return TARGET_MODULE_SCHEMA_20
    # International/English EPD with consolidated A1-A3 and one D column.
    if ('environmental performance results' in joined or 'life cycle impact assessment' in joined
        or 'use of resources' in joined) and 'a1-a3' in joined and 'a4' in joined and 'c4' in joined:
        return TARGET_MODULE_SCHEMA_17
    return None

def _extract_standard_rows_from_page(text,page,source_file,schema_hint=None):
    lines=_lines(text); records=[]
    for i in range(len(lines)):
        indicator,width=_target_indicator_at(lines,i)
        if not indicator: continue
        if len(' '.join(lines[i:i+width]))>220: continue
        schema=_header_schema_near(lines,i) or schema_hint
        local_zone=normalize_text(' '.join(lines[max(0,i-12):min(len(lines),i+12)]))
        page_norm=normalize_text(text)
        if ('parameter' in local_zone and 'pert' in local_zone and 'penrt' in local_zone and
            ('im/einheit' in local_zone or 'im / einheit' in local_zone)):
            continue
        if (('total cycle de vie' in page_norm or 'total fabrication' in page_norm) and
            not ('impacts environnementaux' in page_norm or 'consommation des ressources' in page_norm)):
            continue
        if schema is None: continue
        expected=len(schema); cells=[]; chunk=[]
        for j in range(i+width,min(len(lines),i+width+60)):
            if len(cells)>=expected: break
            if j>i+width and _target_indicator_at(lines,j)[0] and not cells: break
            chunk.append(lines[j]); cells.extend(_cell_tokens([lines[j]]))
        if len(cells)<expected: continue
        cells=cells[:expected]
        unit=detect_unit(chunk,indicator)
        if unit is None:
            head=normalize_text(' '.join(chunk[:10]))
            if indicator in ENERGY_INDICATORS: unit='kWh' if 'kwh' in head else 'MJ'
            elif indicator=='GWP_tot' and 'kg' in head and 'co2' in head: unit='kg CO2 eq.'
        for phase,cell in zip(schema,cells):
            value=parse_number(cell)
            if value is None: continue
            records.append({'source_file':source_file,'indicator':indicator,'phase':phase,'value':value,'unit':unit,'page':page,'method':'native_row','confidence':0.97,'raw_text':' | '.join(lines[i:i+width]+chunk)})
    return records


def _extract_aggregate_total_rows(text,page,source_file):
    lines=_lines(text); norm=normalize_text(' '.join(lines))
    markers=['total fabrication','total mise en oeuvre','total mise en œuvre','total vie en oeuvre','total vie en œuvre','total fin de vie','total cycle de vie']
    if sum(m in norm for m in markers)<4: return []
    records=[]
    for i in range(len(lines)):
        indicator,width=_target_indicator_at(lines,i)
        if not indicator: continue
        cells=[];chunk=[]
        for j in range(i+width,min(len(lines),i+20)):
            if len(cells)>=5: break
            chunk.append(lines[j]);cells.extend(_cell_tokens([lines[j]]))
        if len(cells)>=5:
            v=parse_number(cells[4])
            if v is not None:
                records.append({'source_file':source_file,'indicator':indicator,'phase':'TOTAL','value':v,'unit':detect_unit(chunk,indicator),'page':page,'method':'native_aggregate','confidence':0.99,'raw_text':' | '.join(lines[i:i+8])})
    return records


def _extract_scenario_tables(text,page,source_file):
    lines=_lines(text); joined=normalize_text(' '.join(lines))
    if not ('pert' in joined and 'penrt' in joined): return []
    records=[]
    for i,line in enumerate(lines):
        if normalize_text(line) not in {'parameter','pert'}: continue
        header_zone=normalize_text(' '.join(lines[i:min(len(lines),i+12)]))
        if not all(x in header_zone for x in ['pert','penrt','gwp']): continue
        for j in range(i+1,min(len(lines),i+80)):
            m=re.fullmatch(r'(?:A[1-5]|B[1-7]|C[1-4]|D[1-3])',lines[j].replace(' ',''),re.I)
            if not m: continue
            phase=normalize_phase(m.group(0)); vals=_numeric_tokens(lines[j+1:min(len(lines),j+8)])
            if len(vals)<4: continue
            vals=vals[:4]; epr=parse_number(vals[0]); epnr=parse_number(vals[1]); gwp=parse_number(vals[3])
            if epr is not None: records.append({'source_file':source_file,'indicator':'EPR','phase':phase,'value':epr,'unit':'MJ','page':page,'method':'native_scenario','confidence':0.94,'raw_text':' | '.join(lines[max(0,j-2):j+5])})
            if epnr is not None: records.append({'source_file':source_file,'indicator':'EPNR','phase':phase,'value':epnr,'unit':'MJ','page':page,'method':'native_scenario','confidence':0.94,'raw_text':' | '.join(lines[max(0,j-2):j+5])})
            if gwp is not None: records.append({'source_file':source_file,'indicator':'GWP_tot','phase':phase,'value':gwp,'unit':'kg CO2 eq.','page':page,'method':'native_scenario','confidence':0.94,'raw_text':' | '.join(lines[max(0,j-2):j+5])})
    return records

def _extract_aggregate_total_rows(text,page,source_file):
    lines=_lines(text)
    norm=normalize_text(" ".join(lines))
    markers=[
        "total fabrication",
        "total mise en oeuvre",
        "total mise en œuvre",
        "total vie en oeuvre",
        "total vie en œuvre",
        "total fin de vie",
        "total cycle de vie",
    ]
    if sum(m in norm for m in markers)<4:
        return []

    records=[]
    for i in range(len(lines)):
        indicator,width=_target_indicator_at(lines,i)
        if not indicator:
            continue
        # Capture exactly the next five numeric values, which correspond
        # to Fabrication / Mise en œuvre / Vie en œuvre / Fin de vie / Cycle de vie.
        chunk=[]
        for j in range(i+width,min(len(lines),i+width+15)):
            if j>i+width and _target_indicator_at(lines,j)[0]:
                break
            chunk.append(lines[j])
        cells=_numeric_tokens(chunk)
        if len(cells)>=5:
            v=parse_number(cells[4])
            if v is not None:
                unit=detect_unit(chunk,indicator)
                records.append({
                    "source_file":source_file,
                    "indicator":indicator,
                    "phase":"TOTAL",
                    "value":v,
                    "unit":unit,
                    "page":page,
                    "method":"native_aggregate",
                    "confidence":0.99,
                    "raw_text":" | ".join(lines[i:i+8]),
                })
    return records

def _extract_scenario_tables(text,page,source_file):
    """Extract German-style PERT/PENRT/PEI/GWP tables for D1/D2/D3 sections."""
    lines=_lines(text)
    joined=normalize_text(" ".join(lines))
    if not ("pert" in joined and "penrt" in joined):
        return []

    records=[]
    for i,line in enumerate(lines):
        # A scenario table header is followed by the four parameters.
        if normalize_text(line) not in {"parameter","pert"}:
            continue

        header_zone=" ".join(lines[i:min(len(lines),i+12)])
        if not all(x in normalize_text(header_zone) for x in ["pert","penrt","gwp"]):
            continue

        # Find parameter header position and then rows with exact phase labels.
        for j in range(i+1, min(len(lines), i+60)):
            phase_match=re.fullmatch(r"(?:A[1-5]|B[1-7]|C[1-4]|D[1-3](?:\+C[1-4])?)", lines[j].replace(" ",""), re.I)
            if not phase_match:
                continue

            phase_raw=phase_match.group(0)
            if "+" in phase_raw:
                # Net rows contain composites and are not direct lifecycle modules.
                continue

            phase=normalize_phase(phase_raw)
            vals=_numeric_tokens(lines[j+1:min(len(lines),j+8)])
            if len(vals)<4:
                continue

            vals=vals[:4]
            # Header order: PERT, PENRT, PEI, GWP.
            epr=parse_number(vals[0])
            epnr=parse_number(vals[1])
            gwp=parse_number(vals[3])
            unit="MJ" if any("mj" in normalize_text(x) for x in lines[i:min(len(lines),i+8)]) else "MJ"

            if epr is not None:
                records.append({
                    "source_file":source_file,"indicator":"EPR","phase":phase,
                    "value":epr,"unit":unit,"page":page,
                    "method":"native_scenario","confidence":0.94,
                    "raw_text":" | ".join(lines[max(0,j-2):j+5])
                })
            if epnr is not None:
                records.append({
                    "source_file":source_file,"indicator":"EPNR","phase":phase,
                    "value":epnr,"unit":unit,"page":page,
                    "method":"native_scenario","confidence":0.94,
                    "raw_text":" | ".join(lines[max(0,j-2):j+5])
                })
            if gwp is not None:
                records.append({
                    "source_file":source_file,"indicator":"GWP_tot","phase":phase,
                    "value":gwp,"unit":"kg CO2 eq.","page":page,
                    "method":"native_scenario","confidence":0.94,
                    "raw_text":" | ".join(lines[max(0,j-2):j+5])
                })
    return records

def extract_native_environmental_table(text,page,source_file,schema_hint=None):
    records=[]
    records.extend(_extract_standard_rows_from_page(text,page,source_file,schema_hint=schema_hint))
    records.extend(_extract_aggregate_total_rows(text,page,source_file))
    records.extend(_extract_scenario_tables(text,page,source_file))
    return records

def extract_text_fallback(
    text,
    page,
    source_file
):

    records = []

    if not text:

        return records

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    for line in lines:

        indicator = detect_indicator(
            line
        )

        if indicator is None:

            continue

        phases = list(
            re.finditer(
                r"""
                \b
                (
                    A1[\s\-]?A3
                    |
                    A[1-5]
                    |
                    B[1-7]
                    |
                    C[1-4]
                    |
                    D
                )
                (?:\s*/\s*[A-Z]+)?
                \b
                """,
                line,
                re.IGNORECASE | re.VERBOSE
            )
        )

        if not phases:

            continue

        unit = detect_unit(
            [line],
            indicator
        )

        for phase_match in phases:

            phase = normalize_phase(
                phase_match.group(0)
            )

            if not phase:

                continue

            after = line[
                phase_match.end():
            ]

            value = parse_number(
                after
            )

            if value is None:

                continue

            records.append(
                {
                    "source_file": source_file,
                    "indicator": indicator,
                    "phase": phase,
                    "value": value,
                    "unit": unit,
                    "page": page,
                    "method": "text",
                    "confidence": 0.55,
                    "raw_text": line,
                }
            )

    return records


# ============================================================
# TESSERACT DETECTION
# ============================================================

def find_tesseract():

    paths = [

        shutil.which(
            "tesseract"
        ),

        r"C:\Program Files\Tesseract-OCR\tesseract.exe",

        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",

        r"C:\Users\Public\Tesseract-OCR\tesseract.exe",
    ]

    for path in paths:

        if (
            path
            and os.path.exists(path)
        ):

            return path

    return None


TESSERACT_PATH = (
    find_tesseract()
)


if (
    OCR_AVAILABLE
    and TESSERACT_PATH
):

    pytesseract.pytesseract.tesseract_cmd = (
        TESSERACT_PATH
    )

    try:

        version = (
            pytesseract.get_tesseract_version()
        )

        print(
            "[OCR] Tesseract found:"
        )

        print(
            f"      {TESSERACT_PATH}"
        )

        print(
            f"[OCR] Version: {version}"
        )

    except Exception:

        print(
            "[OCR] Tesseract found."
        )

else:

    print(
        "[OCR] Tesseract unavailable."
    )


# ============================================================
# DEDUPLICATION
# ============================================================

def deduplicate_records(
    records
):

    if not records:

        return []

    df = pd.DataFrame(
        records
    )

    if df.empty:

        return []

    df["value"] = pd.to_numeric(
        df["value"],
        errors="coerce"
    )

    method_priority = {

        "native_row": 8,
        "native_aggregate": 8,
        "native_scenario": 7,

        # Native table
        "table": 6,

        # OCR table
        "ocr": 5,

        # Vertical table
        "table_vertical": 4,

        # Native text
        "text": 2,
    }

    df["_priority"] = (
        df["method"]
        .map(
            method_priority
        )
        .fillna(0)
    )

    df = df.sort_values(
        [
            "source_file",
            "indicator",
            "phase",
            "_priority",
            "confidence",
        ],
        ascending=[
            True,
            True,
            True,
            False,
            False,
        ]
    )

    df = df.drop_duplicates(
        subset=[
            "source_file",
            "indicator",
            "phase",
        ],
        keep="first"
    )

    df = df.drop(
        columns=[
            "_priority"
        ]
    )

    return df.to_dict(
        orient="records"
    )


# ============================================================
# PROCESS ONE PDF
# ============================================================

def process_pdf(pdf_path):
    pdf_path=Path(pdf_path)
    source_file=pdf_path.stem

    print("\n"+"="*70)
    print(f"[processing] {pdf_path.name}")
    print("="*70)

    records=[]
    table_records=extract_tables_from_pdf(pdf_path)
    print(f"  [native tables] {len(table_records)} values")
    records.extend(table_records)

    pages=extract_native_pages(pdf_path)
    schema_hint=_document_schema_hint(pages)
    print(f"  [schema] {schema_hint if schema_hint else 'auto/none'}")
    page_coverage={}
    for page_data in pages:
        page_records=extract_native_environmental_table(
            page_data["text"],page_data["page"],source_file,schema_hint=schema_hint
        )
        if not page_records:
            page_records=extract_text_fallback(
                page_data["text"],page_data["page"],source_file
            )
        page_coverage[page_data["page"]]=page_records
        records.extend(page_records)

    native_count=sum(len(v) for v in page_coverage.values())
    print(f"  [native structured/text] {native_count} values")

    if OCR_AVAILABLE and TESSERACT_PATH:
        ocr_records=[]
        # Only invoke OCR if native extraction did not already recover all
        # three target indicators somewhere in the document. This prevents
        # clean French/German text-table FDES from spending minutes in OCR
        # simply because each indicator lives on a different page.
        native_indicators={r.get("indicator") for r in records}
        need_document_ocr=not {"GWP_tot","EPR","EPNR"}.issubset(native_indicators)
        if need_document_ocr:
            missing_terms={
                "GWP_tot":["gwp","global warming","rechauffement climatique","prg"],
                "EPR":["pert","renewable primary energy","energie primaire renouvelable","utilisation totale des ressources d energie primaire renouvelables"],
                "EPNR":["penrt","non-renewable primary energy","energie primaire non renouvelable","utilisation totale des ressources d energie primaire non renouvelables"],
            }
            for page_data in pages:
                page_no=page_data["page"]
                native=page_coverage.get(page_no,[])
                page_text=normalize_text(page_data.get("text",""))
                missing=[ind for ind in missing_terms if ind not in {r.get("indicator") for r in records}]
                label_present=any(any(term in page_text for term in missing_terms[ind]) for ind in missing)
                if not page_is_ocr_candidate(page_data):
                    continue
                if native and not label_present:
                    continue
                print(f"  [OCR fallback] page {page_no}: document coverage {len(native_indicators)}/3")
                ocr_records.extend(extract_ocr_environmental_table(pdf_path,page_no,source_file))
        print(f"  [OCR fallback] {len(ocr_records)} values")
        records.extend(ocr_records)
    else:
        print("  [OCR] skipped - Tesseract unavailable")

    return deduplicate_records(records)


# ============================================================
# TABLE EXTRACTION WRAPPER
# ============================================================

def extract_tables_from_pdf(
    pdf_path
):

    source_file = Path(
        pdf_path
    ).stem

    tables = extract_pdf_tables(
        pdf_path
    )

    print(
        f"  [tables] "
        f"{len(tables)} tables detected"
    )

    records = []

    for table in tables:

        primary = (
            extract_environmental_table(
                table,
                source_file
            )
        )

        records.extend(
            primary
        )

    return records


# ============================================================
# ADD KWH
# ============================================================

def add_converted_energy(
    df
):

    if df.empty:

        return df

    df["value_kWh"] = pd.NA

    mask = (
        df["indicator"]
        .isin(
            ENERGY_INDICATORS
        )
        &
        df["value"].notna()
    )

    df.loc[
        mask,
        "value_kWh"
    ] = (
        df.loc[
            mask,
            "value"
        ]
        * MJ_TO_KWH
    ).round(4)

    return df


# ============================================================
# SORT OUTPUT
# ============================================================

def sort_output(
    df
):

    if df.empty:

        return df

    phase_rank = {
        phase: index
        for index, phase
        in enumerate(
            PHASE_ORDER
        )
    }

    df["_phase_rank"] = (
        df["phase"]
        .map(
            lambda x:
            phase_rank.get(
                x.split("/")[0],
                999
            )
        )
    )

    df = df.sort_values(
        [
            "source_file",
            "indicator",
            "_phase_rank",
        ]
    )

    df = df.drop(
        columns=[
            "_phase_rank"
        ]
    )

    return df


# ============================================================
# SUMMARY
# ============================================================

def print_summary(
    df
):

    print(
        "\n"
        + "=" * 70
    )

    print(
        "SUMMARY"
    )

    print(
        "=" * 70
    )

    if df.empty:

        print(
            "No values extracted."
        )

        return

    products = (
        df["source_file"]
        .nunique()
    )

    print(
        f"Products processed: "
        f"{products}"
    )

    for indicator in TARGET_INDICATORS:

        sub = df[
            df["indicator"]
            == indicator
        ]

        print(
            f"{indicator:<10}: "
            f"{len(sub):4d} values from "
            f"{sub['source_file'].nunique():d} product(s)"
        )

    print(
        "\n=== Indicator coverage ==="
    )

    for product in sorted(
        df["source_file"].unique()
    ):

        print(
            f"\n{product}:"
        )

        for indicator in TARGET_INDICATORS:

            sub = df[
                (df["source_file"] == product)
                &
                (df["indicator"] == indicator)
            ]

            if sub.empty:

                print(
                    f"  [MISSING] "
                    f"{indicator}"
                )

            else:

                phases = ", ".join(
                    sub["phase"]
                    .astype(str)
                    .tolist()
                )

                print(
                    f"  [OK] "
                    f"{indicator}: "
                    f"{len(sub)} values"
                )

                print(
                    f"       phases: "
                    f"{phases}"
                )


# ============================================================
# REVIEW REPORT
# ============================================================

def create_review_report(
    df,
    output_dir
):

    rows = []

    products = (
        df["source_file"].unique()
        if not df.empty
        else []
    )

    for product in products:

        for indicator in TARGET_INDICATORS:

            sub = df[
                (df["source_file"] == product)
                &
                (df["indicator"] == indicator)
            ]

            if sub.empty:

                rows.append(
                    {
                        "source_file": product,
                        "indicator": indicator,
                        "status": "MISSING",
                        "reason": "No values extracted",
                    }
                )

            else:

                methods = (
                    ", ".join(
                        sorted(
                            sub["method"]
                            .astype(str)
                            .unique()
                        )
                    )
                )

                low_confidence = sub[
                    sub["confidence"] < 0.80
                ]

                if not low_confidence.empty:

                    status = "REVIEW"

                    reason = (
                        f"Fallback extraction: "
                        f"{methods}"
                    )

                elif "ocr" in methods:

                    status = "OCR"

                    reason = (
                        "Values extracted from "
                        "image/table using OCR"
                    )

                else:

                    status = "OK"

                    reason = ""

                rows.append(
                    {
                        "source_file": product,
                        "indicator": indicator,
                        "status": status,
                        "reason": reason,
                    }
                )

    review_df = pd.DataFrame(
        rows
    )

    output_dir = Path(
        output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    path = (
        output_dir
        / "review_required.csv"
    )

    review_df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    return path


# ============================================================
# CHARTS
# ============================================================

def plot_indicators(
    df,
    output_dir="plots"
):

    if df.empty:

        return []

    import matplotlib.pyplot as plt

    output_dir = Path(
        output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    saved = []

    phase_rank = {
        phase: index
        for index, phase
        in enumerate(
            PHASE_ORDER
        )
    }

    for indicator in [
        "GWP_tot",
        "EPR",
        "EPNR",
    ]:

        sub = df[
            df["indicator"]
            == indicator
        ].copy()

        if sub.empty:

            continue

        def scenario_priority(
            phase
        ):

            if "/" not in phase:

                return 0

            scenario = (
                phase.split("/")[1]
            )

            return {
                "R": 1,
                "I": 2,
                "L": 3,
            }.get(
                scenario,
                99
            )

        sub["_base_phase"] = (
            sub["phase"]
            .map(
                lambda x:
                x.split("/")[0]
            )
        )

        sub["_scenario_priority"] = (
            sub["phase"]
            .map(
                scenario_priority
            )
        )

        sub = sub.sort_values(
            "_scenario_priority"
        )

        sub = sub.drop_duplicates(
            subset=[
                "source_file",
                "_base_phase",
            ],
            keep="first"
        )

        if indicator in ENERGY_INDICATORS:

            sub["plot_value"] = pd.to_numeric(
                sub["value_kWh"],
                errors="coerce"
            )

            ylabel = (
                f"{indicator} (kWh)"
            )

        else:

            sub["plot_value"] = pd.to_numeric(
                sub["value"],
                errors="coerce"
            )

            ylabel = (
                "GWP_tot (kg CO2 eq.)"
            )

        pivot = sub.pivot_table(
            index="_base_phase",
            columns="source_file",
            values="plot_value",
            aggfunc="first"
        )

        pivot = pivot.reindex(
            sorted(
                pivot.index,
                key=lambda p:
                phase_rank.get(
                    p,
                    999
                )
            )
        )

        pivot = pivot.dropna(
            axis=0,
            how="all"
        )

        pivot = pivot.dropna(
            axis=1,
            how="all"
        )

        if pivot.empty:

            continue

        ax = pivot.plot(
            kind="bar",
            figsize=(15, 8)
        )

        ax.set_xlabel(
            "Lifecycle phase"
        )

        ax.set_ylabel(
            ylabel
        )

        ax.set_title(
            f"{indicator} by lifecycle phase"
        )

        ax.grid(
            axis="y",
            alpha=0.3
        )

        plt.tight_layout()

        output = (
            output_dir
            / f"{indicator}_by_phase.png"
        )

        plt.savefig(
            output,
            dpi=200
        )

        plt.close()

        saved.append(
            str(output)
        )

    return saved


# ============================================================
# PER-PDF RESULT SUMMARY
# ============================================================

def print_pdf_result(
    pdf_name,
    records
):

    product_df = pd.DataFrame(
        records
    )

    if product_df.empty:

        print(
            f"[!] {pdf_name}: "
            f"no indicator values extracted"
        )

        return

    print(
        f"\n[ok] {pdf_name}: "
        f"{len(product_df)} indicator "
        f"values extracted"
    )

    for indicator in TARGET_INDICATORS:

        count = (
            product_df[
                product_df["indicator"]
                == indicator
            ]
            .shape[0]
        )

        if count:

            print(
                f"     {indicator}: "
                f"{count} values"
            )

        else:

            print(
                f"     [!] "
                f"{indicator}: MISSING"
            )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Extract GWP_tot / EPR / EPNR "
            "from EPD PDFs"
        )
    )

    parser.add_argument(
        "path",
        help=(
            "EPD PDF or directory "
            "containing EPD PDFs"
        )
    )

    parser.add_argument(
        "--out",
        default=(
            "output/EPD_indicators.csv"
        ),
        help="Output CSV"
    )

    parser.add_argument(
        "--jobs",
        type=int,
        default=(
            os.cpu_count()
            or 1
        ),
        help=(
            "Number of PDFs to process in parallel "
            "(default: number of CPU cores). Table/OCR "
            "extraction is CPU-bound and each PDF is "
            "independent, so this is the biggest lever for "
            "speeding up a batch of EPDs. Pass --jobs 1 for "
            "sequential processing (e.g. to keep log output "
            "in file order, or for easier debugging)."
        )
    )

    args = parser.parse_args()

    input_path = Path(
        args.path
    )

    if input_path.is_file():

        pdf_files = [
            input_path
        ]

    elif input_path.is_dir():

        pdf_files = sorted(
            input_path.glob(
                "*.pdf"
            )
        )

    else:

        raise SystemExit(
            f"Path not found: "
            f"{input_path}"
        )

    if not pdf_files:

        raise SystemExit(
            "No PDF files found."
        )

    all_records = []

    # ========================================================
    # PROCESS ALL PDFs
    #
    # Each PDF is independent, so when there's more than one and
    # --jobs > 1, they're distributed across worker processes.
    # Table extraction and OCR are CPU-bound, so this is the
    # single biggest speed lever for a batch of EPDs.
    # ========================================================

    if (
        args.jobs > 1
        and len(pdf_files) > 1
    ):

        print(
            f"\n[parallel] processing "
            f"{len(pdf_files)} PDFs with "
            f"{args.jobs} worker(s)"
        )

        with ProcessPoolExecutor(
            max_workers=args.jobs
        ) as executor:

            futures = {
                executor.submit(
                    process_pdf,
                    pdf_path
                ): pdf_path
                for pdf_path in pdf_files
            }

            for future in as_completed(
                futures
            ):

                pdf_path = futures[
                    future
                ]

                try:

                    records = (
                        future.result()
                    )

                except Exception as exc:

                    print(
                        f"[error] "
                        f"{pdf_path.name}: {exc}"
                    )

                    records = []

                all_records.extend(
                    records
                )

                print_pdf_result(
                    pdf_path.name,
                    records
                )

    else:

        for pdf_path in pdf_files:

            records = process_pdf(
                pdf_path
            )

            all_records.extend(
                records
            )

            print_pdf_result(
                pdf_path.name,
                records
            )

    # ========================================================
    # DATAFRAME
    # ========================================================

    df = pd.DataFrame(
        all_records
    )

    if df.empty:

        print(
            "\nNo data extracted."
        )

        return

    # ========================================================
    # FINAL DEDUPLICATION
    # ========================================================

    records = deduplicate_records(
        df.to_dict(
            orient="records"
        )
    )

    df = pd.DataFrame(
        records
    )

    # ========================================================
    # CONVERSION
    # ========================================================

    df = add_converted_energy(
        df
    )

    # ========================================================
    # SORT
    # ========================================================

    df = sort_output(
        df
    )

    # ========================================================
    # OUTPUT DIRECTORY
    # ========================================================

    output_path = Path(
        args.out
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # CSV
    # ========================================================

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"\nSaved {len(df)} rows to "
        f"{output_path}"
    )

    # ========================================================
    # REVIEW REPORT
    # ========================================================

    review_path = (
        create_review_report(
            df,
            output_path.parent
        )
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    print_summary(
        df
    )

    # ========================================================
    # CHARTS
    # ========================================================

    charts = plot_indicators(
        df
    )

    if charts:

        print(
            "\nSaved charts:"
        )

        for chart in charts:

            print(
                f"  {chart}"
            )

    print(
        "\n=== Output files ==="
    )

    print(
        f"Indicators : "
        f"{output_path}"
    )

    print(
        f"Review     : "
        f"{review_path}"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()