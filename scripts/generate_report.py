"""Reproducible academic report generator (PDF via Playwright two-pass + DOCX).

Generates:
- docs/Rapport_Phishing_IASD01.pdf  (with exact paginated TOC, LOF, LOT)
- docs/Rapport_Phishing_IASD01.docx
from docs/Rapport_Projet.md.
"""

from __future__ import annotations

import html
import re
import sys
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from playwright.sync_api import sync_playwright
from pypdf import PdfReader

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
MD_PATH = DOCS_DIR / "Rapport_Projet.md"
PDF_PATH = DOCS_DIR / "Rapport_Phishing_IASD01.pdf"
DOCX_PATH = DOCS_DIR / "Rapport_Phishing_IASD01.docx"


def math_to_text(expr: str) -> str:
    """Convert LaTeX math expressions to clean Unicode academic notation."""
    out = expr.strip()

    # Protect escaped LaTeX braces \{ and \}
    out = out.replace(r"\{", "@@LBRACE@@").replace(r"\}", "@@RBRACE@@")

    # Convert superscripts/subscripts on simple tokens before \frac so nested braces flatten cleanly
    sup_map = {"0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵",
               "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹", "-": "⁻", "+": "⁺",
               "n": "ⁿ", "i": "ⁱ"}
    sub_map = {"0": "₀", "1": "₁", "2": "₂", "3": "₃", "4": "₄", "5": "₅",
               "6": "₆", "7": "₇", "8": "₈", "9": "₉", "i": "ᵢ", "j": "ⱼ",
               "m": "ₘ", "n": "ₙ", "k": "ₖ"}

    def _sup(m: re.Match) -> str:
        s = m.group(1)
        if all(c in sup_map for c in s):
            return "".join(sup_map[c] for c in s)
        return f"^({s})"

    def _sub(m: re.Match) -> str:
        s = m.group(1)
        if all(c in sub_map for c in s):
            return "".join(sub_map[c] for c in s)
        return f"_{s}"

    out = re.sub(r"\\text\{([^{}]*)\}", r"\1", out)
    out = re.sub(r"\\mathbb\{([^{}]*)\}", r"\1", out)
    out = re.sub(r"\\mathcal\{([^{}]*)\}", r"\1", out)
    out = re.sub(r"\^\{([^{}]+)\}", _sup, out)
    out = re.sub(r"_\{([^{}]+)\}", _sub, out)

    # Handle \frac{a}{b} iteratively after inner braces were simplified
    for _ in range(4):
        out = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1) / (\2)", out)

    # Accents and operators
    out = re.sub(r"\\hat\{([^{}]+)\}", lambda m: m.group(1) + "\u0302", out)
    out = re.sub(r"\\bar\{([^{}]+)\}", lambda m: m.group(1) + "\u0304", out)
    out = re.sub(r"\\tilde\{([^{}]+)\}", lambda m: m.group(1) + "\u0303", out)
    out = re.sub(r"\\arg\\min", "argmin", out)
    out = re.sub(r"\\arg\\max", "argmax", out)

    repl = [
        (r"\\left\s*", ""),
        (r"\\right\s*", ""),
        (r"\\lfloor", "⌊"),
        (r"\\rfloor", "⌋"),
        (r"\\mapsto\b", "↦"),
        (r"\\min\b", "min"),
        (r"\\max\b", "max"),
        (r"\\ln\b", "ln"),
        (r"\\ge\b", "≥"),
        (r"\\le\b", "≤"),
        (r"\\neq\b", "≠"),
        (r"\\approx\b", "≈"),
        (r"\\equiv\b", "≡"),
        (r"\\pm\b", "±"),
        (r"\\times\b", "×"),
        (r"\\cdot\b", "·"),
        (r"\\gg\b", "≫"),
        (r"\\ll\b", "≪"),
        (r"\\in\b", "∈"),
        (r"\\notin\b", "∉"),
        (r"\\subset\b", "⊂"),
        (r"\\subseteq\b", "⊆"),
        (r"\\setminus\b", "∖"),
        (r"\\cap\b", "∩"),
        (r"\\cup\b", "∪"),
        (r"\\mid\b", "|"),
        (r"\\to\b", "→"),
        (r"\\rightarrow\b", "→"),
        (r"\\longrightarrow\b", "⟶"),
        (r"\\dots\b", "…"),
        (r"\\ldots\b", "…"),
        (r"\\partial", "∂"),
        (r"\\log\b", "log"),
        (r"\\exp\b", "exp"),
        (r"\\sqrt\{([^{}]+)\}", r"√(\1)"),
        (r"\\sum", "∑"),
        (r"\\prod", "∏"),
        (r"\\phi_0", "φ₀"),
        (r"\\phi_i", "φᵢ"),
        (r"\\phi", "φ"),
        (r"\\alpha", "α"),
        (r"\\beta", "β"),
        (r"\\gamma", "γ"),
        (r"\\nu", "ν"),
        (r"\\mu", "μ"),
        (r"\\sigma", "σ"),
        (r"\\eta", "η"),
        (r"\\rho", "ρ"),
        (r"\\chi", "χ"),
        (r"\\omega", "ω"),
        (r"\\epsilon", "ε"),
        (r"\\Delta", "Δ"),
        (r"\\quad", "  "),
        (r"\\qquad", "    "),
        (r"\\,", " "),
        (r"\\;", " "),
        (r"\\!", ""),
    ]
    for pat, sub in repl:
        out = re.sub(pat, sub, out)

    out = re.sub(r"\^([0-9])", lambda m: sup_map.get(m.group(1), m.group(0)), out)
    out = re.sub(r"_([0-9imnk])", lambda m: sub_map.get(m.group(1), m.group(0)), out)
    out = out.replace("{", "").replace("}", "")
    out = out.replace("@@LBRACE@@", "{").replace("@@RBRACE@@", "}")
    return out.strip()


def format_inline(text: str, for_html: bool = True) -> str:
    """Format inline Markdown and LaTeX math into HTML or plain text."""
    # Protect escaped dollars \$
    text = text.replace(r"\$", "@@DOLLAR@@")
    text = re.sub(r"\$\$(.+?)\$\$", lambda m: math_to_text(m.group(1)), text)
    text = re.sub(r"\$([^$\n]+?)\$", lambda m: math_to_text(m.group(1)), text)
    text = text.replace("@@DOLLAR@@", "$")

    if not for_html:
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
        return re.sub(r"\*\*(.+?)\*\*|`([^`]+)`|\*(.+?)\*",
                      lambda m: m.group(1) or m.group(2) or m.group(3), text)

    code_tokens: list[str] = []

    def _stash_code(m: re.Match) -> str:
        idx = len(code_tokens)
        code_tokens.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"@@CODE{idx}@@"

    stashed = re.sub(r"`([^`]+)`", _stash_code, text)
    escaped = html.escape(stashed)
    escaped = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)",
                     r'<a href="\2" class="ext-link">\1</a>', escaped)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*(.+?)\*", r"<em>\1</em>", escaped)
    for idx, code_html in enumerate(code_tokens):
        escaped = escaped.replace(f"@@CODE{idx}@@", code_html)
    return escaped


def resolve_img(rel_path: str) -> Path:
    return (DOCS_DIR / rel_path).resolve()


def slugify(text: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return clean[:60] or "sec"


def parse_markdown_structure(md_text: str):
    """Parse markdown into cover + preliminary + chapters HTML and collect TOC/LOF/LOT metadata."""
    lines = md_text.splitlines()
    prelim_html: list[str] = []
    body_html: list[str] = []
    toc_entries: list[dict] = []
    lof_entries: list[dict] = []
    lot_entries: list[dict] = []

    in_prelim = True
    cover_done = False
    i = 0

    def _target() -> list[str]:
        return prelim_html if in_prelim else body_html

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # First major separator after title block -> end of cover
        if stripped == "---":
            if not cover_done:
                cover_done = True
            i += 1
            continue

        # Main title (# ...) -> handled in sober cover template
        if line.startswith("# ") and not cover_done:
            i += 1
            continue

        # Display equation block ($$ ... $$)
        if stripped.startswith("$$"):
            eq_lines = [stripped]
            if not (stripped.endswith("$$") and len(stripped) > 4):
                i += 1
                while i < len(lines):
                    eq_lines.append(lines[i])
                    if lines[i].strip().endswith("$$"):
                        break
                    i += 1
            raw_eq = " ".join(eq_lines).strip()
            raw_eq = raw_eq.strip("$").strip()
            _target().append(f'<div class="eq-block">{html.escape(math_to_text(raw_eq))}</div>')
            i += 1
            continue

        # Code block ```
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            code_txt = html.escape("\n".join(code_lines))
            _target().append(
                f'<pre class="code-block" data-lang="{html.escape(lang)}"><code>{code_txt}</code></pre>'
            )
            i += 1
            continue

        # H2 Heading
        if line.startswith("## "):
            title = line[3:].strip()
            is_chapter = (
                title.startswith("Chapitre ")
                or title.startswith("Conclusion")
                or title.startswith("Bibliographie")
                or title.startswith("Annexes")
            )
            if is_chapter:
                in_prelim = False
            anchor = f"h2-{len(toc_entries) + 1}-{slugify(title)}"
            cls = "chapter-title" if is_chapter else "prelim-title"
            _target().append(f'<h2 id="{anchor}" class="{cls}">{format_inline(title)}</h2>')
            toc_entries.append({"level": 2, "title": format_inline(title, for_html=False),
                                "anchor": anchor, "is_chapter": is_chapter})
            i += 1
            continue

        # H3 Heading
        if line.startswith("### "):
            title = line[4:].strip()
            anchor = f"h3-{len(toc_entries) + 1}-{slugify(title)}"
            _target().append(f'<h3 id="{anchor}">{format_inline(title)}</h3>')
            toc_entries.append({"level": 3, "title": format_inline(title, for_html=False),
                                "anchor": anchor, "is_chapter": False})
            i += 1
            continue

        # H4 Heading
        if line.startswith("#### "):
            title = line[5:].strip()
            _target().append(f"<h4>{format_inline(title)}</h4>")
            i += 1
            continue

        # Blockquote (> ...)
        if stripped.startswith("> "):
            q_lines = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            _target().append(f'<blockquote class="callout">{format_inline(" ".join(q_lines))}</blockquote>')
            continue

        # Image (![alt](path)) possibly followed by *Figure N — ...*
        img_match = re.match(r"^!\[(.*?)\]\((.+?)\)$", stripped)
        if img_match:
            alt = img_match.group(1)
            img_path = resolve_img(img_match.group(2))
            caption_plain = alt
            caption_html = format_inline(alt)
            if i + 1 < len(lines) and lines[i + 1].strip().startswith("*Figure"):
                raw_cap = lines[i + 1].strip().strip("*")
                caption_plain = format_inline(raw_cap, for_html=False)
                caption_html = format_inline(raw_cap)
                i += 1

            fig_num_m = re.match(r"^(Figure\s+\d+)\s*[—–-]\s*(.+)$", caption_plain)
            fig_id = f"fig-{len(lof_entries) + 1}"
            if fig_num_m:
                lof_entries.append({"label": fig_num_m.group(1), "title": caption_plain, "anchor": fig_id})

            is_capture = "captures" in str(img_path).lower()
            fig_cls = "figure-card figure-capture" if is_capture else "figure-card"
            _target().append(
                f'<figure id="{fig_id}" class="{fig_cls}">'
                f'<img src="{img_path.as_uri()}" alt="{html.escape(alt)}">'
                f'<figcaption>{caption_html}</figcaption>'
                f"</figure>"
            )
            i += 1
            continue

        # Markdown Table
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            aligns_raw = [c.strip() for c in lines[i + 1].strip().strip("|").split("|")]
            aligns = []
            for a in aligns_raw:
                if a.endswith(":") and not a.startswith(":"):
                    aligns.append("right")
                elif a.startswith(":") and a.endswith(":"):
                    aligns.append("center")
                else:
                    aligns.append("left")
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1

            # Check optional *Tableau N — ...* caption right after table
            tbl_caption_html = ""
            tbl_id = f"tbl-{len(lot_entries) + 1}"
            if i < len(lines) and not lines[i].strip():
                if i + 1 < len(lines) and lines[i + 1].strip().startswith("*Tableau"):
                    i += 1
            if i < len(lines) and lines[i].strip().startswith("*Tableau"):
                raw_tcap = lines[i].strip().strip("*")
                tcap_plain = format_inline(raw_tcap, for_html=False)
                tbl_caption_html = f'<div class="table-caption">{format_inline(raw_tcap)}</div>'
                lot_entries.append({"title": tcap_plain, "anchor": tbl_id})
                i += 1

            th_cells = "".join(
                f'<th style="text-align:{aligns[k] if k < len(aligns) else "left"}">{format_inline(h)}</th>'
                for k, h in enumerate(headers)
            )
            tbody_rows = []
            for r in rows:
                tds = "".join(
                    f'<td style="text-align:{aligns[k] if k < len(aligns) else "left"}">{format_inline(c)}</td>'
                    for k, c in enumerate(r)
                )
                tbody_rows.append(f"<tr>{tds}</tr>")
            table_cls = "data-table compact-table" if len(rows) > 15 or len(headers) >= 7 else "data-table"
            wrap_cls = "table-wrap table-wrap-flow" if len(rows) > 15 else "table-wrap"
            _target().append(
                f'<div id="{tbl_id}" class="{wrap_cls}">'
                f'<table class="{table_cls}"><thead><tr>{th_cells}</tr></thead>'
                f'<tbody>{"".join(tbody_rows)}</tbody></table>'
                f'{tbl_caption_html}</div>'
            )
            continue

        # Standalone caption line (*Tableau ...* or *Figure ...*)
        if stripped.startswith("*Tableau") or stripped.startswith("*Figure"):
            raw_cap = stripped.strip("*")
            _target().append(f'<p class="standalone-caption">{format_inline(raw_cap)}</p>')
            i += 1
            continue

        # Unordered list
        if re.match(r"^[-*]\s+", stripped):
            items = []
            while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]):
                item_txt = re.sub(r"^\s*[-*]\s+", "", lines[i]).strip()
                items.append(f"<li>{format_inline(item_txt)}</li>")
                i += 1
            _target().append(f"<ul>{''.join(items)}</ul>")
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < len(lines) and re.match(r"^\s*\d+\.\s+", lines[i]):
                item_txt = re.sub(r"^\s*\d+\.\s+", "", lines[i]).strip()
                items.append(f"<li>{format_inline(item_txt)}</li>")
                i += 1
            _target().append(f"<ol>{''.join(items)}</ol>")
            continue

        # Paragraph (collect consecutive non-special lines)
        para_lines = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (not nxt or nxt == "---" or nxt.startswith("#") or nxt.startswith("```")
                    or nxt.startswith("$$") or nxt.startswith("|") or nxt.startswith("> ")
                    or re.match(r"^!\[", nxt) or re.match(r"^[-*]\s+", nxt)
                    or re.match(r"^\d+\.\s+", nxt)):
                break
            para_lines.append(nxt)
            i += 1
        _target().append(f"<p>{format_inline(' '.join(para_lines))}</p>")

    return "\n".join(prelim_html), "\n".join(body_html), toc_entries, lof_entries, lot_entries


def build_cover_html() -> str:
    return """
<section class="cover-page">
  <div class="cover-top-band">
    <div class="cover-code">PROJET ACADÉMIQUE DATA MINING · PROJ-IASD01</div>
    <div class="cover-year">Année Universitaire 2025–2026</div>
  </div>
  <div class="cover-center">
    <div class="cover-badge">MÉMOIRE TECHNIQUE ET SCIENTIFIQUE</div>
    <h1 class="cover-title">Détection des Sites Web de Phishing par Classification Supervisée, Calibration Probabiliste et Explicabilité TreeSHAP</h1>
    <p class="cover-subtitle">Application Web PhishGuard · Corpus PhiUSIIL (235 795 URLs brutes / 235 370 dédoublonnées) · Audit de Biais, Protocoles Sans Fuite &amp; Inférence Temps Réel</p>
    <div class="cover-rule"></div>
    <table class="cover-meta-table">
      <tr><th>Identifiant du Projet</th><td><strong>PROJ-IASD01</strong> (Application : <em>PhishGuard</em>)</td></tr>
      <tr><th>Branche &amp; Version</th><td><code>feature/siad14-improvements</code></td></tr>
      <tr><th>Équipe (Anonymat Strict)</th><td><strong>IASD01</strong> (Leader), <strong>IASD15</strong>, <strong>SIAD14</strong>, <strong>SIAD19</strong>, <strong>SIAD20</strong></td></tr>
      <tr><th>Conformité Cours</th><td>≥ 10 000 obs. (235 370) · ≥ 10 attributs (56 / 18 / 10) · 62 tests stats · GridSearchCV · GroupKFold K=5 · 0 Deep Learning / LLM</td></tr>
    </table>
  </div>
  <div class="cover-kpi-strip">
    <div class="ckpi"><span class="ckpi-v">235 370</span><span class="ckpi-l">URLs dédoublonnées</span></div>
    <div class="ckpi"><span class="ckpi-v">219 094</span><span class="ckpi-l">Hôtes distincts</span></div>
    <div class="ckpi"><span class="ckpi-v">0,9982</span><span class="ckpi-l">PR-AUC Exp. C (HistGB)</span></div>
    <div class="ckpi"><span class="ckpi-v">62</span><span class="ckpi-l">Tests formels (FDR)</span></div>
    <div class="ckpi"><span class="ckpi-v">0,00054</span><span class="ckpi-l">ECE calibrée (C)</span></div>
  </div>
</section>
"""


def render_front_lists(toc_entries: list[dict], lof_entries: list[dict], lot_entries: list[dict],
                       page_map: dict[str, str]) -> str:
    toc_rows = []
    for entry in toc_entries:
        pg = page_map.get(entry["anchor"], "—")
        cls = "toc-l2" if entry["level"] == 2 else "toc-l3"
        toc_rows.append(
            f'<div class="toc-row {cls}">'
            f'<a href="#{entry["anchor"]}" class="toc-title">{html.escape(entry["title"])}</a>'
            f'<span class="toc-dots"></span>'
            f'<span class="toc-pg">{pg}</span></div>'
        )

    lof_rows = []
    for entry in lof_entries:
        pg = page_map.get(entry["anchor"], "—")
        lof_rows.append(
            f'<div class="toc-row toc-l3">'
            f'<a href="#{entry["anchor"]}" class="toc-title">{html.escape(entry["title"])}</a>'
            f'<span class="toc-dots"></span>'
            f'<span class="toc-pg">{pg}</span></div>'
        )

    lot_rows = []
    for entry in lot_entries:
        pg = page_map.get(entry["anchor"], "—")
        lot_rows.append(
            f'<div class="toc-row toc-l3">'
            f'<a href="#{entry["anchor"]}" class="toc-title">{html.escape(entry["title"])}</a>'
            f'<span class="toc-dots"></span>'
            f'<span class="toc-pg">{pg}</span></div>'
        )

    return f"""
<section class="front-section page-break">
  <h2 class="prelim-title">Table des Matières</h2>
  <div class="toc-list">{''.join(toc_rows)}</div>
</section>
<section class="front-section page-break">
  <h2 class="prelim-title">Liste des Figures</h2>
  <div class="toc-list">{''.join(lof_rows)}</div>
  <h2 class="prelim-title" style="margin-top: 22pt;">Liste des Tableaux</h2>
  <div class="toc-list">{''.join(lot_rows)}</div>
</section>
"""


CSS_STYLE = """
@page {
  size: A4 portrait;
  margin: 21mm 19mm 21mm 19mm;
}
@page :first {
  margin: 16mm 18mm 16mm 18mm;
}
* { box-sizing: border-box; }
body {
  font-family: "Segoe UI", "Liberation Sans", Arial, sans-serif;
  font-size: 10.5pt;
  line-height: 1.5;
  color: #1c2430;
  margin: 0;
  padding: 0;
}
.cover-page {
  min-height: 256mm;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  border: 1.5pt solid #16324f;
  padding: 20mm 16mm;
  background: #ffffff;
  page-break-after: always;
}
.cover-top-band {
  display: flex;
  justify-content: space-between;
  border-bottom: 2pt solid #16324f;
  padding-bottom: 8pt;
  font-size: 9.5pt;
  font-weight: 700;
  color: #16324f;
  letter-spacing: 0.4pt;
}
.cover-badge {
  display: inline-block;
  background: #16324f;
  color: #ffffff;
  padding: 4pt 10pt;
  font-size: 9pt;
  font-weight: 700;
  letter-spacing: 0.8pt;
  margin-bottom: 14pt;
}
.cover-title {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 21pt;
  line-height: 1.25;
  color: #0f2236;
  margin: 0 0 12pt 0;
}
.cover-subtitle {
  font-size: 11.5pt;
  color: #3d4f63;
  line-height: 1.45;
  margin: 0 0 18pt 0;
}
.cover-rule {
  height: 2pt;
  width: 65mm;
  background: #2b6cb0;
  margin-bottom: 18pt;
}
.cover-meta-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 10pt;
}
.cover-meta-table th, .cover-meta-table td {
  border: 0.75pt solid #d0d9e3;
  padding: 7pt 10pt;
  text-align: left;
}
.cover-meta-table th {
  width: 34%;
  background: #f3f6fa;
  color: #16324f;
  font-weight: 600;
}
.cover-kpi-strip {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 8pt;
  border-top: 1.5pt solid #16324f;
  padding-top: 12pt;
}
.ckpi {
  background: #f6f8fb;
  border: 0.75pt solid #d7e0ea;
  padding: 7pt 6pt;
  text-align: center;
}
.ckpi-v {
  display: block;
  font-size: 13pt;
  font-weight: 700;
  color: #16324f;
}
.ckpi-l {
  display: block;
  font-size: 7.8pt;
  color: #4a5c70;
  margin-top: 2pt;
}
.page-break { page-break-before: always; }
.chapter-title {
  page-break-before: always;
  font-family: Georgia, "Times New Roman", serif;
  font-size: 16pt;
  color: #0f2236;
  border-bottom: 1.8pt solid #16324f;
  padding-bottom: 5pt;
  margin: 0 0 12pt 0;
}
.prelim-title {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 14.5pt;
  color: #0f2236;
  border-bottom: 1.5pt solid #2b6cb0;
  padding-bottom: 4pt;
  margin: 14pt 0 10pt 0;
}
h3 {
  font-size: 12pt;
  color: #16324f;
  margin: 14pt 0 6pt 0;
  page-break-after: avoid;
}
h4 {
  font-size: 10.8pt;
  color: #27496d;
  margin: 10pt 0 4pt 0;
  page-break-after: avoid;
}
p {
  margin: 0 0 7.5pt 0;
  text-align: justify;
}
ul, ol {
  margin: 4pt 0 9pt 0;
  padding-left: 18pt;
}
li { margin-bottom: 3.5pt; }
code {
  font-family: Consolas, "Courier New", monospace;
  font-size: 9pt;
  background: #f1f4f8;
  color: #16324f;
  padding: 0.5pt 3pt;
  border-radius: 2pt;
}
pre.code-block {
  background: #f5f7fa;
  border: 0.75pt solid #d4dde7;
  border-left: 3pt solid #16324f;
  padding: 8pt 10pt;
  font-family: Consolas, "Courier New", monospace;
  font-size: 8.4pt;
  line-height: 1.4;
  white-space: pre-wrap;
  word-break: break-word;
  break-inside: avoid;
  margin: 8pt 0 10pt 0;
}
.eq-block {
  background: #f8fafc;
  border: 0.75pt solid #dce4ee;
  border-left: 3pt solid #2b6cb0;
  padding: 8pt 12pt;
  margin: 8pt 0 10pt 0;
  text-align: center;
  font-family: "Cambria Math", "Segoe UI Symbol", Georgia, serif;
  font-size: 10.5pt;
  color: #0f2236;
  break-inside: avoid;
}
blockquote.callout {
  background: #f2f6fb;
  border-left: 3pt solid #2b6cb0;
  margin: 8pt 0 10pt 0;
  padding: 8pt 12pt;
  font-size: 9.8pt;
  color: #1d3557;
  break-inside: avoid;
}
.table-wrap {
  margin: 9pt 0 11pt 0;
  break-inside: avoid;
}
.table-wrap-flow {
  break-inside: auto;
}
table.data-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 8.7pt;
}
table.compact-table {
  font-size: 7.7pt;
}
table.data-table th {
  background: #16324f;
  color: #ffffff;
  font-weight: 600;
  padding: 5pt 6pt;
  border: 0.6pt solid #16324f;
}
table.data-table td {
  padding: 4pt 6pt;
  border: 0.6pt solid #d0d8e2;
  vertical-align: top;
}
table.data-table tbody tr:nth-child(even) {
  background: #f7f9fc;
}
.table-caption {
  font-size: 8.8pt;
  font-style: italic;
  color: #3b4b5e;
  text-align: center;
  margin-top: 4pt;
}
figure.figure-card {
  margin: 10pt 0 12pt 0;
  padding: 6pt;
  border: 0.75pt solid #dce3ec;
  background: #ffffff;
  text-align: center;
  break-inside: avoid;
}
figure.figure-card img {
  max-width: 100%;
  max-height: 92mm;
  width: auto;
  height: auto;
  display: block;
  margin: 0 auto;
}
figure.figure-capture img {
  max-height: 98mm;
  border: 0.5pt solid #cfd8e3;
}
figcaption {
  font-size: 8.7pt;
  font-style: italic;
  color: #364557;
  margin-top: 5pt;
  line-height: 1.35;
}
.toc-list { font-size: 9.3pt; }
.toc-row {
  display: flex;
  align-items: baseline;
  margin-bottom: 3pt;
}
.toc-l2 { font-weight: 700; color: #0f2236; margin-top: 4pt; }
.toc-l3 { padding-left: 14pt; color: #2b3b4e; font-size: 8.7pt; }
.toc-title {
  color: inherit;
  text-decoration: none;
  flex-shrink: 1;
}
.toc-dots {
  flex: 1;
  border-bottom: 1pt dotted #b8c4d0;
  margin: 0 6pt;
}
.toc-pg {
  font-weight: 600;
  color: #16324f;
  min-width: 18pt;
  text-align: right;
}
a.ext-link { color: #1f5a96; text-decoration: none; }
"""


def build_full_html(prelim_html: str, front_lists_html: str, body_html: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>PROJ-IASD01 — PhishGuard — Mémoire Académique</title>
<style>{CSS_STYLE}</style>
</head>
<body>
{build_cover_html()}
<section class="prelim-section">
{prelim_html}
</section>
{front_lists_html}
<main class="report-body">
{body_html}
</main>
</body>
</html>"""


def render_pdf_playwright(html_content: str, out_pdf: Path) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(html_content)
        tmp_path = Path(tmp.name)

    header_tpl = (
        "<div style='width:100%;font-size:8px;color:#5a6b7d;padding:0 19mm;"
        "display:flex;justify-content:space-between;border-bottom:0.5pt solid #d8e0ea;'>"
        "<span>PROJ-IASD01 — PhishGuard</span>"
        "<span>Détection de Phishing · Classification &amp; TreeSHAP</span>"
        "</div>"
    )
    footer_tpl = (
        "<div style='width:100%;font-size:8px;color:#5a6b7d;padding:0 19mm;"
        "display:flex;justify-content:space-between;'>"
        "<span>Équipe : IASD01 · IASD15 · SIAD14 · SIAD19 · SIAD20</span>"
        "<span>Page <span class='pageNumber'></span> / <span class='totalPages'></span></span>"
        "</div>"
    )
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page()
            page.goto(tmp_path.as_uri(), wait_until="networkidle")
            page.pdf(
                path=str(out_pdf),
                format="A4",
                print_background=True,
                display_header_footer=True,
                header_template=header_tpl,
                footer_template=footer_tpl,
                margin={"top": "21mm", "bottom": "21mm", "left": "19mm", "right": "19mm"},
            )
            browser.close()
    finally:
        tmp_path.unlink(missing_ok=True)


def extract_page_map(pdf_path: Path, toc_entries: list[dict],
                     lof_entries: list[dict], lot_entries: list[dict]) -> dict[str, str]:
    """Scan generated PDF pages to find exact 1-based page numbers for headings, figures, tables."""
    reader = PdfReader(str(pdf_path))
    pages_norm = []
    for page in reader.pages:
        txt = re.sub(r"\s+", " ", page.extract_text() or "")
        pages_norm.append(txt)

    # Locate front-matter boundaries so TOC/LOF/LOT never match themselves
    toc_start = 2
    front_end = 4
    for idx, txt in enumerate(pages_norm):
        if idx >= 1 and "Table des Matières" in txt:
            toc_start = idx + 1
            break
    for idx in range(toc_start - 1, len(pages_norm)):
        if "Chapitre 1 —" in pages_norm[idx] and "Table des Matières" not in pages_norm[idx] and "1.1 " in pages_norm[idx]:
            front_end = idx + 1
            break

    page_map: dict[str, str] = {}

    def _find_page(needle: str, min_page: int, max_page: int | None = None) -> str:
        norm_needle = re.sub(r"\s+", " ", needle).strip()
        probe = norm_needle[:55]
        end_idx = len(pages_norm) if max_page is None else min(len(pages_norm), max_page)
        for idx in range(max(0, min_page - 1), end_idx):
            if probe in pages_norm[idx]:
                return str(idx + 1)
        return "—"

    for entry in toc_entries:
        if entry["is_chapter"] or re.match(r"^(\d+\.\d+|Annexe\s+[A-Z])", entry["title"]):
            page_map[entry["anchor"]] = _find_page(entry["title"], min_page=front_end)
        else:
            page_map[entry["anchor"]] = _find_page(entry["title"], min_page=2, max_page=toc_start - 1)

    for entry in lof_entries:
        page_map[entry["anchor"]] = _find_page(entry["title"], min_page=front_end)
    for entry in lot_entries:
        page_map[entry["anchor"]] = _find_page(entry["title"], min_page=front_end)
    return page_map


def export_docx(md_text: str, out_docx: Path) -> None:
    """Export clean structured DOCX version alongside PDF."""
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    title_p = doc.add_heading("PROJ-IASD01 — PhishGuard", level=0)
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub = doc.add_paragraph(
        "Détection des Sites Web de Phishing par Classification Supervisée, "
        "Calibration Probabiliste et Explicabilité TreeSHAP\n"
        "Équipe : IASD01, IASD15, SIAD14, SIAD19, SIAD20"
    )
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    for line in md_text.splitlines():
        s = line.strip()
        if not s or s == "---" or s.startswith("```"):
            continue
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            h = line[3:].strip()
            if h.startswith("Chapitre ") or h.startswith("Conclusion") or h.startswith("Bibliographie") or h.startswith("Annexes"):
                doc.add_page_break()
            doc.add_heading(format_inline(h, for_html=False), level=1)
        elif line.startswith("### "):
            doc.add_heading(format_inline(line[4:].strip(), for_html=False), level=2)
        elif line.startswith("#### "):
            doc.add_heading(format_inline(line[5:].strip(), for_html=False), level=3)
        elif re.match(r"^!\[(.*?)\]\((.+?)\)$", s):
            m = re.match(r"^!\[(.*?)\]\((.+?)\)$", s)
            img_p = resolve_img(m.group(2))
            if img_p.exists():
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.add_run().add_picture(str(img_p), width=Inches(5.8))
        elif s.startswith("|"):
            continue  # tables kept concise in PDF; plain summary in DOCX
        else:
            p = doc.add_paragraph(format_inline(s, for_html=False))
            for run in p.runs:
                run.font.color.rgb = RGBColor(0x1C, 0x24, 0x30)

    doc.save(str(out_docx))


def main() -> int:
    md_text = MD_PATH.read_text(encoding="utf-8")
    prelim_html, body_html, toc_entries, lof_entries, lot_entries = parse_markdown_structure(md_text)

    # Pass 1: placeholder page numbers
    front_pass1 = render_front_lists(toc_entries, lof_entries, lot_entries, {})
    html_pass1 = build_full_html(prelim_html, front_pass1, body_html)
    render_pdf_playwright(html_pass1, PDF_PATH)

    # Pass 2 & Pass 3 (convergence check)
    prev_map: dict[str, str] = {}
    for _pass in range(2):
        page_map = extract_page_map(PDF_PATH, toc_entries, lof_entries, lot_entries)
        front_final = render_front_lists(toc_entries, lof_entries, lot_entries, page_map)
        html_final = build_full_html(prelim_html, front_final, body_html)
        render_pdf_playwright(html_final, PDF_PATH)
        if page_map == prev_map:
            break
        prev_map = page_map

    reader = PdfReader(str(PDF_PATH))
    n_pages = len(reader.pages)
    print(f"PDF généré : {PDF_PATH} ({n_pages} pages, {PDF_PATH.stat().st_size / (1024*1024):.2f} Mo)")

    export_docx(md_text, DOCX_PATH)
    print(f"DOCX généré : {DOCX_PATH} ({DOCX_PATH.stat().st_size / (1024*1024):.2f} Mo)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
