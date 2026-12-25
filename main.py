import base64
import gc
import html
import io
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
import traceback
import uuid
from pathlib import Path as FsPath
from typing import List
from urllib.parse import quote

import fitz  # PyMuPDF
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import (
    Arc,
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    PathPatch,
    Polygon,
    Rectangle,
)
from matplotlib.path import Path as MplPath
import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

app = FastAPI(title="2-AI Notes Studio PDF API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS = {}


# --- Helper 0: Exact Output Filename (Bina Space: OriginalName(.).pdf) ---
def make_dot_pdf_name(original_name: str) -> str:
    base = os.path.basename((original_name or "notes.pdf").strip())
    if base.lower().endswith(".pdf"):
        base = base[:-4]
    if base.endswith("(.)"):
        return f"{base}.pdf"
    return f"{base}(.).pdf"


# --- Helper 1: Smart Auto-Retry for 503 High Demand & 429 Rate Limits ---
def generate_with_retry(client, model_name, contents, config, log_fn=None, max_attempts=6):
    wait_schedule = [3, 6, 12, 20, 30]
    last_err = None
    for attempt in range(1, max_attempts + 1):
        try:
            return client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
        except Exception as e:
            last_err = e
            err_lower = str(e).lower()
            is_transient = any(
                k in err_lower
                for k in [
                    "503",
                    "unavailable",
                    "high demand",
                    "overloaded",
                    "429",
                    "resource_exhausted",
                    "rate limit",
                    "timed out",
                    "timeout",
                ]
            )
            if is_transient and attempt < max_attempts:
                wait_sec = wait_schedule[min(attempt - 1, len(wait_schedule) - 1)]
                if log_fn:
                    log_fn(
                        "SYS",
                        f"Gemini server busy (503/429). Waiting {wait_sec}s before auto-retry {attempt}/{max_attempts - 1}...",
                    )
                time.sleep(wait_sec)
                continue
            raise last_err


# --- Helper 2: Ligatures & Control Character Safety ---
LIGATURE_MAP = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u00a0": " ",
}

_XML_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _safe_html(text) -> str:
    return html.escape(_XML_CTRL_RE.sub("", str(text or "")))


def clean_ligatures(text: str) -> str:
    for bad, good in LIGATURE_MAP.items():
        if bad in text:
            text = text.replace(bad, good)
    return text


def clean_ascii_math_for_table(text: str) -> str:
    s = str(text)
    replacements = [
        ("sqrt(2)", "√2"),
        ("sqrt(3)", "√3"),
        ("sqrt(5)", "√5"),
        ("sqrt(c)", "√c"),
        ("alpha", "α"),
        ("beta", "β"),
        (" != ", " ≠ "),
        ("<->", "⇌"),
        ("->", "→"),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    return s


def parse_json_safe(raw_text: str):
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


# --- Helper 3: Real PDF FontWeight Inspector (Preserves Variable/Type3 Bold Fonts) ---
def _clean_font_key(name: str) -> str:
    if not name:
        return ""
    s = name.lstrip("/").strip()
    if "+" in s:
        s = s.split("+", 1)[1]
    return s.lower()


def build_font_meta(doc):
    bold_keys = set()
    italic_keys = set()
    serif_keys = set()
    bold_words = ("bold", "black", "heavy", "demi", "semibold", "extrabold", "ultrabold")
    serif_words = ("serif", "times", "georgia", "cambria", "garamond", "palatino", "minion")

    def mark_keys(keys, is_b=False, is_i=False):
        for k in set(keys):
            if not k:
                continue
            if is_b or any(w in k for w in bold_words):
                bold_keys.add(k)
            if is_i or "italic" in k or "oblique" in k:
                italic_keys.add(k)
            if any(w in k for w in serif_words):
                serif_keys.add(k)

    def inspect_descriptor(desc_xref: int, keys: list):
        try:
            d_obj = doc.xref_object(desc_xref) or ""
        except Exception:
            return
        fn_m = re.search(r"/FontName\s*/([^\s/<>\[\]()]+)", d_obj)
        if fn_m:
            keys.append(_clean_font_key(fn_m.group(1)))
        fw_m = re.search(r"/FontWeight\s+(\d+)", d_obj)
        weight = int(fw_m.group(1)) if fw_m else 0
        fl_m = re.search(r"/Flags\s+(\d+)", d_obj)
        fl_val = int(fl_m.group(1)) if fl_m else 0
        ia_m = re.search(r"/ItalicAngle\s+(-?[\d.]+)", d_obj)
        italic_angle = float(ia_m.group(1)) if ia_m else 0.0
        mark_keys(
            keys,
            is_b=(weight >= 600 or bool(fl_val & (1 << 18))),
            is_i=(bool(fl_val & (1 << 6)) or abs(italic_angle) > 0.1),
        )

    for page in doc:
        for f in page.get_fonts(full=True):
            xref = f[0]
            basefont = f[3] or ""
            keys = [_clean_font_key(basefont)] if basefont else []
            try:
                f_obj = doc.xref_object(xref) or ""
            except Exception:
                f_obj = ""

            for pat in (r"/BaseFont\s*/([^\s/<>\[\]()]+)", r"/FontName\s*/([^\s/<>\[\]()]+)"):
                for m in re.finditer(pat, f_obj):
                    keys.append(_clean_font_key(m.group(1)))
            mark_keys(keys)

            fd_m = re.search(r"/FontDescriptor\s+(\d+)\s+0\s+R", f_obj)
            if fd_m:
                inspect_descriptor(int(fd_m.group(1)), list(keys))

            df_obj_str = ""
            df_inline = re.search(r"/DescendantFonts\s*\[\s*(\d+)\s+0\s+R", f_obj)
            df_indirect = re.search(r"/DescendantFonts\s+(\d+)\s+0\s+R", f_obj)
            try:
                if df_inline:
                    df_obj_str = doc.xref_object(int(df_inline.group(1))) or ""
                elif df_indirect:
                    arr_str = doc.xref_object(int(df_indirect.group(1))) or ""
                    m_sub = re.search(r"(\d+)\s+0\s+R", arr_str)
                    if m_sub:
                        df_obj_str = doc.xref_object(int(m_sub.group(1))) or ""
            except Exception:
                df_obj_str = ""

            if df_obj_str:
                sub_fd = re.search(r"/FontDescriptor\s+(\d+)\s+0\s+R", df_obj_str)
                if sub_fd:
                    inspect_descriptor(int(sub_fd.group(1)), list(keys))

    return bold_keys, italic_keys, serif_keys


# --- Helper 4: Detect Vector Bullet Dots (3x3 pt circles) ---
def extract_bullet_dots(page):
    dots = []
    try:
        drawings = page.get_drawings()
    except Exception:
        return dots
    for d in drawings:
        r = d.get("rect")
        if r is None:
            continue
        w = r.x1 - r.x0
        h = r.y1 - r.y0
        if 1.5 <= w <= 6.5 and 1.5 <= h <= 6.5 and d.get("fill") is not None:
            dots.append((r.x0, r.x1, (r.y0 + r.y1) / 2.0))
    return dots


# --- Helper 5: Structure-Faithful Zero-Change PDF Extraction ---
NEW_PARA_START_RE = re.compile(
    r"^(•|●|▪|◦|-\s|–\s|\*\s|\[VV IMP\]|\[V IMP\]|\[IMP\]|"
    r"CHAPTER\s+\d+|Chapter\s+\d+|CLASS\s+\d+|UNIT\s+|Unit\s+|"
    r"Section\s+[A-Z0-9]|Q\d+[\.\):]|Question\s*\d+|\d+\.\s|"
    r"Total Weightage:|Overall\s|Core Sub-Topics|Exam Trend|Toughness Level|"
    r"Note\s*\(|Section Appearance|Answer:|Reasoning:|Linked Concepts|"
    r"Concept Overview:|NCERT Reference:|Sub-Topic Importance|\[Draw\s|\[Examiner|\[Optional)",
    re.IGNORECASE,
)


def _normalize_para_runs(runs: list):
    merged = []
    for r in runs:
        if not r["text"]:
            continue
        if (
            merged
            and merged[-1]["bold"] == r["bold"]
            and merged[-1]["italic"] == r["italic"]
            and merged[-1]["size"] == r["size"]
            and merged[-1]["color"] == r["color"]
            and merged[-1]["serif"] == r["serif"]
        ):
            merged[-1]["text"] += r["text"]
        else:
            merged.append(dict(r))

    while merged and not merged[0]["text"].strip():
        merged.pop(0)
    if merged:
        merged[0]["text"] = merged[0]["text"].lstrip()
    while merged and not merged[-1]["text"].strip():
        merged.pop()
    if merged:
        merged[-1]["text"] = merged[-1]["text"].rstrip()

    full_text = "".join(r["text"] for r in merged)
    return merged, full_text


def extract_document_from_pdf(pdf_bytes: bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    bold_keys, italic_keys, serif_keys = build_font_meta(doc)

    first_rect = doc[0].rect
    page_w = float(first_rect.width)
    page_h = float(first_rect.height)

    all_pages_lines = []
    global_x0s, global_x1s, global_y0s, global_y1s = [], [], [], []

    for p_idx, page in enumerate(doc):
        bullet_dots = extract_bullet_dots(page)
        used_dots = set()
        pdict = page.get_text("dict")
        page_lines = []

        for b in pdict.get("blocks", []):
            if b.get("type") != 0:
                continue
            for ln in b.get("lines", []):
                spans = ln.get("spans", [])
                line_runs = []
                max_size = 0.0
                bold_chars = 0
                total_chars = 0

                for sp in spans:
                    raw_t = clean_ligatures(sp.get("text", ""))
                    if not raw_t:
                        continue
                    size = round(float(sp.get("size", 10.5)), 1)
                    flags = int(sp.get("flags", 0))
                    fkey = _clean_font_key(sp.get("font", ""))

                    is_bold = bool(flags & 16) or (fkey in bold_keys) or any(
                        w in fkey for w in ("bold", "black", "heavy", "demi", "semibold")
                    )
                    is_italic = bool(flags & 2) or (fkey in italic_keys) or (
                        "italic" in fkey or "oblique" in fkey
                    )
                    is_serif = (fkey in serif_keys) or any(
                        w in fkey for w in ("serif", "times", "georgia", "cambria", "garamond")
                    )
                    c_int = int(sp.get("color", 0))
                    color_rgb = ((c_int >> 16) & 255, (c_int >> 8) & 255, c_int & 255)

                    line_runs.append(
                        {
                            "text": raw_t,
                            "size": size,
                            "bold": is_bold,
                            "italic": is_italic,
                            "serif": is_serif,
                            "color": color_rgb,
                        }
                    )
                    sl = len(raw_t.strip())
                    if sl > 0:
                        max_size = max(max_size, size)
                        total_chars += sl
                        if is_bold:
                            bold_chars += sl

                line_text = "".join(r["text"] for r in line_runs).strip()
                if not line_text:
                    continue

                x0, y0, x1, y1 = [float(v) for v in ln.get("bbox", (21, 21, page_w - 21, 35))]
                has_bullet = False
                bullet_x0 = None
                for di, (dx0, dx1, dy_mid) in enumerate(bullet_dots):
                    if di in used_dots:
                        continue
                    if (y0 - 3.0) <= dy_mid <= (y1 + 3.0) and 2.0 <= (x0 - dx1) <= 32.0:
                        has_bullet = True
                        bullet_x0 = dx0
                        used_dots.add(di)
                        break

                page_lines.append(
                    {
                        "runs": line_runs,
                        "text": line_text,
                        "x0": x0,
                        "y0": y0,
                        "x1": x1,
                        "y1": y1,
                        "height": max(y1 - y0, max_size, 10.0),
                        "max_size": max_size or 10.5,
                        "is_all_bold": total_chars > 0 and (bold_chars / total_chars) >= 0.85,
                        "has_bullet": has_bullet,
                        "bullet_x0": bullet_x0,
                    }
                )
                global_x0s.append(x0)
                global_x1s.append(x1)
                if p_idx > 0:
                    global_y0s.append(y0)
                global_y1s.append(y1)

        page_lines.sort(key=lambda l: (round(l["y0"], 1), round(l["x0"], 1)))
        all_pages_lines.append((page.rect.width, page.rect.height, page_lines))

    doc.close()

    base_left = min(global_x0s) if global_x0s else 24.0
    max_right_x = max(global_x1s) if global_x1s else (page_w - 24.0)
    left_margin = max(18.0, min(48.0, base_left))
    right_margin = max(18.0, min(48.0, page_w - max_right_x))
    top_margin = max(20.0, min(44.0, (min(global_y0s) if global_y0s else 24.0)))
    bottom_margin = max(20.0, min(44.0, page_h - (max(global_y1s) if global_y1s else (page_h - 28.0))))

    layout = {
        "page_w": page_w,
        "page_h": page_h,
        "left_margin": left_margin,
        "right_margin": right_margin,
        "top_margin": top_margin,
        "bottom_margin": bottom_margin,
        "base_left": base_left,
        "max_right_x": max_right_x,
    }

    blocks = []
    idx = 0
    bullet_count = 0
    bold_head_count = 0

    for pw, _ph, page_lines in all_pages_lines:
        if not page_lines:
            continue

        for ln in page_lines:
            mid = (ln["x0"] + ln["x1"]) / 2.0
            ln["is_centered"] = (
                abs(mid - (pw / 2.0)) <= 14.0
                and (ln["x0"] - base_left) >= 24.0
                and (max_right_x - ln["x1"]) >= 24.0
            )

        curr_runs = []
        curr_meta = None
        prev_line = None

        def flush_para():
            nonlocal idx, bullet_count, bold_head_count
            if not curr_runs or curr_meta is None:
                return
            norm_runs, full_text = _normalize_para_runs(curr_runs)
            if full_text:
                if curr_meta["has_bullet"]:
                    bullet_count += 1
                if curr_meta["is_all_bold"]:
                    bold_head_count += 1
                blocks.append(
                    {
                        "id": f"B{idx}",
                        "text": full_text,
                        "runs": norm_runs,
                        "max_size": curr_meta["max_size"],
                        "is_all_bold": curr_meta["is_all_bold"],
                        "has_bullet": curr_meta["has_bullet"],
                        "bullet_x0": curr_meta["bullet_x0"],
                        "first_x0": curr_meta["first_x0"],
                        "wrap_x0": curr_meta["wrap_x0"],
                        "is_centered": curr_meta["is_centered"],
                        "space_before_pt": curr_meta["space_before_pt"],
                    }
                )
                idx += 1

        for ln in page_lines:
            if prev_line is None:
                curr_runs = list(ln["runs"])
                curr_meta = {
                    "max_size": ln["max_size"],
                    "is_all_bold": ln["is_all_bold"],
                    "has_bullet": ln["has_bullet"],
                    "bullet_x0": ln["bullet_x0"],
                    "first_x0": ln["x0"],
                    "wrap_x0": ln["x0"],
                    "is_centered": ln["is_centered"],
                    "starts_numbered": bool(re.match(r"^\d+\.\s", ln["text"])) and ln["x0"] > base_left + 8.0,
                    "space_before_pt": 0.0,
                }
                prev_line = ln
                continue

            v_gap = ln["y0"] - prev_line["y1"]
            size_diff = abs(ln["max_size"] - prev_line["max_size"])
            prev_short = prev_line["x1"] < (max_right_x - 50.0)
            prev_ends_sentence = prev_line["text"].endswith((".", ":", "?", "!", ")", "]"))

            is_numbered_hang = (
                curr_meta["starts_numbered"]
                and not ln["has_bullet"]
                and not NEW_PARA_START_RE.match(ln["text"])
                and 4.0 <= (ln["x0"] - curr_meta["first_x0"]) <= 22.0
                and v_gap <= max(prev_line["height"] * 0.45, 5.0)
                and size_diff < 1.0
            )

            indent_changed = abs(ln["x0"] - prev_line["x0"]) > 6.0 and not is_numbered_hang

            start_new = (
                ln["has_bullet"]
                or indent_changed
                or v_gap > max(prev_line["height"] * 0.42, 4.8)
                or size_diff >= 1.0
                or ln["is_centered"] != prev_line["is_centered"]
                or bool(NEW_PARA_START_RE.match(ln["text"]))
                or (prev_line["is_all_bold"] and not ln["is_all_bold"])
                or (prev_short and (prev_ends_sentence or prev_line["is_all_bold"] or prev_line["max_size"] >= 11.5))
            )

            if start_new:
                flush_para()
                sb = min(14.0, round(max(0.0, v_gap - 1.5), 1)) if v_gap > 3.0 else 0.0
                curr_runs = list(ln["runs"])
                curr_meta = {
                    "max_size": ln["max_size"],
                    "is_all_bold": ln["is_all_bold"],
                    "has_bullet": ln["has_bullet"],
                    "bullet_x0": ln["bullet_x0"],
                    "first_x0": ln["x0"],
                    "wrap_x0": ln["x0"],
                    "is_centered": ln["is_centered"],
                    "starts_numbered": bool(re.match(r"^\d+\.\s", ln["text"])) and ln["x0"] > base_left + 8.0,
                    "space_before_pt": sb,
                }
            else:
                prev_t = "".join(r["text"] for r in curr_runs).rstrip()
                next_t = ln["text"].lstrip()
                if prev_t.endswith("-") and not prev_t.endswith(" -") and next_t and next_t[0].isalnum():
                    curr_runs.extend(ln["runs"])
                else:
                    spacer = dict(curr_runs[-1])
                    spacer["text"] = " "
                    curr_runs.append(spacer)
                    curr_runs.extend(ln["runs"])
                curr_meta["max_size"] = max(curr_meta["max_size"], ln["max_size"])
                curr_meta["is_all_bold"] = curr_meta["is_all_bold"] and ln["is_all_bold"]
                if is_numbered_hang:
                    curr_meta["wrap_x0"] = ln["x0"]

            prev_line = ln

        flush_para()

    layout["bullet_count"] = bullet_count
    layout["bold_head_count"] = bold_head_count
    layout["word_count"] = sum(len(b["text"].split()) for b in blocks)
    return blocks, layout


# ==========================================================
# STRICT OPT-IN DETERMINISTIC TEXT EDITS (ZERO AI — ONLY [[...]] COMMANDS)
# ==========================================================
def _delete_span_from_runs(runs, start, end):
    new_runs = []
    pos = 0
    for r in runs:
        t = r["text"]
        r_start, r_end = pos, pos + len(t)
        pos = r_end
        if r_end <= start or r_start >= end:
            new_runs.append(dict(r))
        else:
            left = t[: max(0, start - r_start)]
            right = t[max(0, end - r_start) :]
            combined = left + right
            if combined:
                nr = dict(r)
                nr["text"] = combined
                new_runs.append(nr)
    return new_runs


def _replace_span_in_runs(runs, start, end, replacement):
    new_runs = []
    pos = 0
    inserted = False
    for r in runs:
        t = r["text"]
        r_start, r_end = pos, pos + len(t)
        pos = r_end
        if r_end <= start or r_start >= end:
            new_runs.append(dict(r))
        else:
            left = t[: max(0, start - r_start)]
            right = t[max(0, end - r_start) :]
            mid = replacement if not inserted else ""
            inserted = True
            combined = left + mid + right
            if combined:
                nr = dict(r)
                nr["text"] = combined
                new_runs.append(nr)
    return new_runs


def apply_strict_text_edits(blocks: list, prompt_text: str):
    if not prompt_text or "[[" not in prompt_text:
        return blocks, {"active": False, "deleted": 0, "replaced": 0, "added": 0}

    cmds = re.findall(
        r"\[\[(DELETE_BRACKET|DELETE_TEXT|DELETE_BLOCK|REPLACE_TEXT|ADD_AFTER|ADD_BEFORE)\s*:\s*(.+?)\]\]",
        prompt_text,
        re.DOTALL,
    )
    if not cmds:
        return blocks, {"active": False, "deleted": 0, "replaced": 0, "added": 0}

    stats = {"active": True, "deleted": 0, "replaced": 0, "added": 0}
    work = [dict(b, runs=[dict(r) for r in b["runs"]]) for b in blocks]

    for cmd_type, raw_arg in cmds:
        arg = raw_arg.strip()
        if not arg:
            continue

        if cmd_type == "DELETE_BRACKET":
            prefix = arg if arg.startswith("[") else "[" + arg
            pat_full = re.compile(re.escape(prefix) + r"[^\]]*\]", re.IGNORECASE)
            pat_open = re.compile(re.escape(prefix), re.IGNORECASE)
            next_work = []
            skipping_unclosed = False
            for b in work:
                full = "".join(r["text"] for r in b["runs"])
                if skipping_unclosed:
                    close_i = full.find("]")
                    if close_i == -1:
                        continue
                    runs = _delete_span_from_runs(b["runs"], 0, close_i + 1)
                    skipping_unclosed = False
                    new_full = "".join(r["text"] for r in runs).strip()
                    if new_full:
                        b["runs"] = runs
                        b["text"] = new_full
                        next_work.append(b)
                    continue

                matches = list(pat_full.finditer(full))
                if matches:
                    runs = b["runs"]
                    for m in reversed(matches):
                        runs = _delete_span_from_runs(runs, m.start(), m.end())
                        stats["deleted"] += 1
                    new_full = "".join(r["text"] for r in runs).strip()
                    if new_full:
                        b["runs"] = runs
                        b["text"] = new_full
                        next_work.append(b)
                    continue

                open_m = pat_open.search(full)
                if open_m:
                    runs = _delete_span_from_runs(b["runs"], open_m.start(), len(full))
                    stats["deleted"] += 1
                    skipping_unclosed = True
                    new_full = "".join(r["text"] for r in runs).strip()
                    if new_full:
                        b["runs"] = runs
                        b["text"] = new_full
                        next_work.append(b)
                    continue

                next_work.append(b)
            work = next_work

        elif cmd_type == "DELETE_TEXT":
            next_work = []
            for b in work:
                full = "".join(r["text"] for r in b["runs"])
                if arg not in full:
                    next_work.append(b)
                    continue
                runs = b["runs"]
                start = full.find(arg)
                positions = []
                while start != -1:
                    positions.append((start, start + len(arg)))
                    start = full.find(arg, start + len(arg))
                for s_i, e_i in reversed(positions):
                    runs = _delete_span_from_runs(runs, s_i, e_i)
                    stats["deleted"] += 1
                new_full = "".join(r["text"] for r in runs).strip()
                if new_full:
                    b["runs"] = runs
                    b["text"] = new_full
                    next_work.append(b)
            work = next_work

        elif cmd_type == "DELETE_BLOCK":
            next_work = []
            for b in work:
                if arg in b["text"]:
                    stats["deleted"] += 1
                    continue
                next_work.append(b)
            work = next_work

        elif cmd_type == "REPLACE_TEXT" and ">>>" in arg:
            old_s, new_s = [x.strip() for x in arg.split(">>>", 1)]
            if not old_s:
                continue
            for b in work:
                full = "".join(r["text"] for r in b["runs"])
                if old_s not in full:
                    continue
                runs = b["runs"]
                start = full.find(old_s)
                positions = []
                while start != -1:
                    positions.append((start, start + len(old_s)))
                    start = full.find(old_s, start + len(old_s))
                for s_i, e_i in reversed(positions):
                    runs = _replace_span_in_runs(runs, s_i, e_i, new_s)
                    stats["replaced"] += 1
                b["runs"] = runs
                b["text"] = "".join(r["text"] for r in runs).strip()

        elif cmd_type in ("ADD_AFTER", "ADD_BEFORE") and ">>>" in arg:
            anchor, new_txt = [x.strip() for x in arg.split(">>>", 1)]
            if not anchor or not new_txt:
                continue
            for i, b in enumerate(work):
                if anchor in b["text"]:
                    new_block = {
                        "id": f"B_ADD_{stats['added']}",
                        "text": new_txt,
                        "runs": [
                            {
                                "text": new_txt,
                                "size": 10.5,
                                "bold": False,
                                "italic": False,
                                "serif": True,
                                "color": (0, 0, 0),
                            }
                        ],
                        "max_size": 10.5,
                        "is_all_bold": False,
                        "has_bullet": False,
                        "bullet_x0": None,
                        "first_x0": b.get("first_x0", 22.0),
                        "wrap_x0": b.get("first_x0", 22.0),
                        "is_centered": False,
                        "space_before_pt": 4.0,
                    }
                    ins_idx = i + 1 if cmd_type == "ADD_AFTER" else i
                    work.insert(ins_idx, new_block)
                    stats["added"] += 1
                    break

    for new_i, b in enumerate(work):
        b["id"] = f"B{new_i}"
    return work, stats


def strip_strict_edit_tags(prompt_text: str) -> str:
    return re.sub(
        r"\[\[(?:DELETE_BRACKET|DELETE_TEXT|DELETE_BLOCK|REPLACE_TEXT|ADD_AFTER|ADD_BEFORE)\s*:\s*.+?\]\]",
        "",
        prompt_text or "",
        flags=re.DOTALL,
    ).strip()


# --- Helper 6: Low-Token Planner & Local Context ---
def build_low_token_index(blocks: list) -> str:
    lines = []
    for b in blocks:
        t = b["text"]
        if (
            b.get("is_all_bold")
            or b.get("max_size", 10.5) >= 11.5
            or re.match(r"^(Q\d+|SECTION|CHAPTER|\d+\.|\[Draw|\[Examiner|Case Study)", t, re.IGNORECASE)
        ):
            lines.append(f"[{b['id']}] {t[:320]}")
        else:
            lines.append(f"[{b['id']}] {t[:180]}")
    return "\n".join(lines)


def get_local_context(blocks: list, anchor_id: str, window: int = 5) -> str:
    target_idx = -1
    for i, b in enumerate(blocks):
        if b["id"] == anchor_id:
            target_idx = i
            break
    if target_idx == -1:
        subset = blocks[:10]
    else:
        start = max(0, target_idx - window)
        end = min(len(blocks), target_idx + window + 1)
        subset = blocks[start:end]
    return "\n".join([f"[{b['id']}] {b['text'][:420]}" for b in subset])


# ==========================================================
# MULTI-SUBJECT SCIENTIFIC DRAWING PRIMITIVES (Physics, Chemistry, Maths, Science)
# ==========================================================
def strip_code_fences(code_str: str) -> str:
    s = code_str.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:python)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _fix_latex_escapes_for_mpl(code_str: str) -> str:
    for bad, good in [
        ("\x09heta", "θ"),
        ("\x09au", "τ"),
        ("\x09imes", "×"),
        ("\x08eta", "β"),
        ("\x07lpha", "α"),
        ("\x0dho", "ρ"),
    ]:
        code_str = code_str.replace(bad, good)

    for pat, uni in [
        (r"\\+theta\b", "θ"),
        (r"\\+tau\b", "τ"),
        (r"\\+beta\b", "β"),
        (r"\\+alpha\b", "α"),
        (r"\\+rho\b", "ρ"),
        (r"\\+lambda\b", "λ"),
        (r"\\+sigma\b", "σ"),
        (r"\\+epsilon\b", "ε"),
        (r"\\+pi\b", "π"),
        (r"\\+perp\b", "⊥"),
        (r"\\+propto\b", "∝"),
        (r"\\+times\b", "×"),
        (r"\\+Delta\b", "Δ"),
        (r"\\+Omega\b", "Ω"),
        (r"\\+mu\b", "μ"),
        (r"\\+rightarrow\b", "→"),
        (r"\\+rightleftharpoons\b", "⇌"),
    ]:
        code_str = re.sub(pat, uni, code_str)

    code_str = code_str.replace(r"\'", "'")
    return code_str


def plot_electric_field_lines(
    ax,
    charges,
    xlim=(-3.2, 3.2),
    ylim=(-2.6, 2.6),
    color="#1D4ED8",
    title="",
    neutral_point=None,
    n_lines_per_unit=12,
):
    """Exact Coulomb vector-field streamline plotter (ZERO crossing lines)."""
    nx, ny = 240, 240
    x = np.linspace(xlim[0], xlim[1], nx)
    y = np.linspace(ylim[0], ylim[1], ny)
    X, Y = np.meshgrid(x, y)
    Ex = np.zeros_like(X)
    Ey = np.zeros_like(Y)
    for cx, cy, q, _ in charges:
        dx = X - cx
        dy = Y - cy
        r2 = dx**2 + dy**2 + 0.015
        r3 = np.power(r2, 1.5)
        Ex += q * dx / r3
        Ey += q * dy / r3

    seeds = []
    r_seed = 0.28
    for cx, cy, q, _ in charges:
        count = max(8, int(abs(q) * n_lines_per_unit))
        angles = np.linspace(0, 2 * np.pi, count, endpoint=False) + (np.pi / count)
        for ang in angles:
            sx = cx + r_seed * np.cos(ang)
            sy = cy + r_seed * np.sin(ang)
            if xlim[0] + 0.05 < sx < xlim[1] - 0.05 and ylim[0] + 0.05 < sy < ylim[1] - 0.05:
                seeds.append([sx, sy])
    seed_arr = np.array(seeds) if seeds else None

    ax.streamplot(
        X, Y, Ex, Ey,
        start_points=seed_arr,
        color=color,
        linewidth=1.35,
        arrowsize=1.35,
        arrowstyle="->",
        integration_direction="both",
        broken_streamlines=False,
    )

    for cx, cy, q, lbl in charges:
        fc = "#DC2626" if q > 0 else "#2563EB"
        ax.add_patch(Circle((cx, cy), 0.24, facecolor=fc, edgecolor="#0F172A", linewidth=1.3, zorder=10))
        ax.text(cx, cy, str(lbl), color="white", ha="center", va="center", fontsize=11, fontweight="bold", zorder=11)

    if neutral_point is not None:
        nxp, nyp, nlbl = neutral_point
        ax.plot(nxp, nyp, "ko", markersize=5.5, zorder=12)
        ax.text(
            nxp, nyp - 0.36, str(nlbl),
            color="#0F172A", ha="center", va="top", fontsize=9.2, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF3C7", edgecolor="#D97706", lw=0.9),
            zorder=12,
        )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=11.2, fontweight="bold", pad=10, color="#0F172A")


def draw_cylinder_3d(
    ax,
    cx,
    cy,
    radius,
    length,
    orientation="vertical",
    edgecolor="#1D4ED8",
    facecolor="#DBEAFE",
    alpha=0.22,
    linestyle="--",
    linewidth=1.7,
    aspect_ratio=0.30,
    zorder=3,
):
    """
    True 3D perspective cylinder with elliptical caps (NOT a flat 2D box).
    Use orientation='vertical' for infinite wire / mensuration cylinders,
    and orientation='horizontal' for Gaussian pillboxes piercing an infinite plane sheet.
    """
    r = float(radius)
    L = float(length)
    persp = r * float(aspect_ratio)

    if orientation == "vertical":
        y_bot = cy - L / 2.0
        y_top = cy + L / 2.0
        ax.add_patch(Rectangle((cx - r, y_bot), 2 * r, L, facecolor=facecolor, edgecolor="none", alpha=alpha, zorder=zorder))
        ax.plot([cx - r, cx - r], [y_bot, y_top], color=edgecolor, lw=linewidth, ls=linestyle, zorder=zorder + 1)
        ax.plot([cx + r, cx + r], [y_bot, y_top], color=edgecolor, lw=linewidth, ls=linestyle, zorder=zorder + 1)
        ax.add_patch(Ellipse((cx, y_top), 2 * r, 2 * persp, facecolor=facecolor, edgecolor=edgecolor, lw=linewidth, ls=linestyle, alpha=min(alpha + 0.16, 0.55), zorder=zorder + 2))
        ax.add_patch(Arc((cx, y_bot), 2 * r, 2 * persp, angle=0, theta1=180, theta2=360, color=edgecolor, lw=linewidth, ls=linestyle, zorder=zorder + 2))
        ax.add_patch(Arc((cx, y_bot), 2 * r, 2 * persp, angle=0, theta1=0, theta2=180, color=edgecolor, lw=linewidth * 0.75, ls=":", alpha=0.65, zorder=zorder + 1))
    else:
        x_left = cx - L / 2.0
        x_right = cx + L / 2.0
        ax.add_patch(Rectangle((x_left, cy - r), L, 2 * r, facecolor=facecolor, edgecolor="none", alpha=alpha, zorder=zorder))
        ax.plot([x_left, x_right], [cy + r, cy + r], color=edgecolor, lw=linewidth, ls=linestyle, zorder=zorder + 1)
        ax.plot([x_left, x_right], [cy - r, cy - r], color=edgecolor, lw=linewidth, ls=linestyle, zorder=zorder + 1)
        ax.add_patch(Ellipse((x_left, cy), 2 * persp, 2 * r, facecolor=facecolor, edgecolor=edgecolor, lw=linewidth, ls=linestyle, alpha=min(alpha + 0.18, 0.55), zorder=zorder + 2))
        ax.add_patch(Ellipse((x_right, cy), 2 * persp, 2 * r, facecolor=facecolor, edgecolor=edgecolor, lw=linewidth, ls=linestyle, alpha=min(alpha + 0.18, 0.55), zorder=zorder + 2))
        ax.add_patch(Ellipse((cx, cy), 2 * persp, 2 * r, facecolor="#93C5FD", edgecolor=edgecolor, lw=linewidth * 0.9, ls="-", alpha=0.38, zorder=zorder + 2))


def draw_plane_sheet_3d(
    ax,
    cx,
    cy,
    width=1.35,
    height=3.8,
    skew_y=0.52,
    facecolor="#FEE2E2",
    edgecolor="#DC2626",
    charge_sign="+",
    zorder=2,
):
    """True 3D tilted perspective infinite charged plane sheet with neatly spaced + / - signs."""
    hw = width / 2.0
    hh = height / 2.0
    pts = [
        (cx - hw, cy - hh + skew_y),
        (cx + hw, cy - hh - skew_y),
        (cx + hw, cy + hh - skew_y),
        (cx - hw, cy + hh + skew_y),
    ]
    ax.add_patch(Polygon(pts, closed=True, facecolor=facecolor, edgecolor=edgecolor, lw=1.7, alpha=0.72, zorder=zorder))
    if charge_sign:
        for row_f in (-0.74, -0.38, 0.38, 0.74):
            for col_f in (-0.42, 0.42):
                px = cx + col_f * hw
                py = cy + row_f * hh - col_f * skew_y
                ax.text(px, py, str(charge_sign), color=edgecolor, ha="center", va="center", fontsize=11, fontweight="bold", zorder=zorder + 1)


def draw_sphere_3d(
    ax,
    cx,
    cy,
    radius,
    edgecolor="#0F172A",
    facecolor="#FEF3C7",
    alpha=0.25,
    linestyle="-",
    linewidth=1.8,
    zorder=3,
):
    """True 3D perspective sphere/shell with solid front equator and dashed back equator."""
    r = float(radius)
    ax.add_patch(Circle((cx, cy), r, facecolor=facecolor, edgecolor="none", alpha=alpha, zorder=zorder))
    ax.add_patch(Circle((cx, cy), r, facecolor="none", edgecolor=edgecolor, lw=linewidth, ls=linestyle, zorder=zorder + 1))
    ax.add_patch(Arc((cx, cy), 2 * r, 0.52 * r, angle=0, theta1=180, theta2=360, color=edgecolor, lw=linewidth * 0.7, ls="-", alpha=0.55, zorder=zorder + 1))
    ax.add_patch(Arc((cx, cy), 2 * r, 0.52 * r, angle=0, theta1=0, theta2=180, color=edgecolor, lw=linewidth * 0.65, ls=":", alpha=0.45, zorder=zorder + 1))


def draw_cone_3d(
    ax,
    cx,
    y_base,
    radius,
    height,
    edgecolor="#1E3A8A",
    facecolor="#DBEAFE",
    alpha=0.28,
    linewidth=1.7,
    zorder=3,
):
    """True 3D perspective cone for Maths mensuration."""
    r = float(radius)
    h = float(height)
    persp = r * 0.28
    apex = (cx, y_base + h)
    ax.add_patch(Polygon([(cx - r, y_base), (cx + r, y_base), apex], closed=True, facecolor=facecolor, edgecolor="none", alpha=alpha, zorder=zorder))
    ax.plot([cx - r, apex[0]], [y_base, apex[1]], color=edgecolor, lw=linewidth, zorder=zorder + 1)
    ax.plot([cx + r, apex[0]], [y_base, apex[1]], color=edgecolor, lw=linewidth, zorder=zorder + 1)
    ax.add_patch(Arc((cx, y_base), 2 * r, 2 * persp, angle=0, theta1=180, theta2=360, color=edgecolor, lw=linewidth, zorder=zorder + 2))
    ax.add_patch(Arc((cx, y_base), 2 * r, 2 * persp, angle=0, theta1=0, theta2=180, color=edgecolor, lw=linewidth * 0.75, ls=":", alpha=0.65, zorder=zorder + 1))


def draw_benzene_ring(ax, cx, cy, radius=0.9, edgecolor="#0F172A", lw=1.8, aromatic_circle=True, zorder=4):
    """Crisp hexagonal benzene/cycloalkane ring for Chemistry diagrams. Returns 6 vertex (x, y) coords."""
    angles = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, 7)
    xs = cx + radius * np.cos(angles)
    ys = cy + radius * np.sin(angles)
    ax.plot(xs, ys, color=edgecolor, lw=lw, zorder=zorder)
    if aromatic_circle:
        ax.add_patch(Circle((cx, cy), radius * 0.62, facecolor="none", edgecolor=edgecolor, lw=lw * 0.85, zorder=zorder))
    return [(float(xs[i]), float(ys[i])) for i in range(6)]


def _check_figure_text_quality(fig):
    """
    Zero-token autonomous geometric QA check:
    Catches overlapping text labels inside any subplot BEFORE wasting Leader AI tokens!
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    issues = []

    for ax in fig.get_axes():
        boxes = []
        for t in ax.texts:
            txt = (t.get_text() or "").strip()
            if not txt or len(txt) <= 2:
                continue
            try:
                bb = t.get_window_extent(renderer=renderer)
            except Exception:
                continue
            if bb.width <= 1 or bb.height <= 1:
                continue
            boxes.append((txt, bb))

        for i in range(len(boxes)):
            t1, b1 = boxes[i]
            a1 = b1.width * b1.height
            for j in range(i + 1, len(boxes)):
                t2, b2 = boxes[j]
                ix0 = max(b1.x0, b2.x0)
                iy0 = max(b1.y0, b2.y0)
                ix1 = min(b1.x1, b2.x1)
                iy1 = min(b1.y1, b2.y1)
                if ix1 > ix0 and iy1 > iy0:
                    inter = (ix1 - ix0) * (iy1 - iy0)
                    a2 = b2.width * b2.height
                    if inter / min(a1, a2) > 0.20:
                        issues.append(f"Overlapping labels: '{t1[:26]}' and '{t2[:26]}'")
    return issues


def render_matplotlib_figure(code_str: str):
    buf = io.BytesIO()
    plt.clf()
    plt.close("all")
    cleaned = _fix_latex_escapes_for_mpl(strip_code_fences(code_str))
    cleaned = re.sub(r"plt\.show\s*\([^)]*\)", "pass", cleaned)
    cleaned = re.sub(r"plt\.savefig\s*\([^)]*\)", "pass", cleaned)
    cleaned = re.sub(r"fig\.savefig\s*\([^)]*\)", "pass", cleaned)

    exec_globals = {
        "__builtins__": __builtins__,
        "plt": plt,
        "np": np,
        "patches": patches,
        "FancyBboxPatch": FancyBboxPatch,
        "FancyArrowPatch": FancyArrowPatch,
        "Circle": Circle,
        "Rectangle": Rectangle,
        "Polygon": Polygon,
        "Arc": Arc,
        "Ellipse": Ellipse,
        "PathPatch": PathPatch,
        "MplPath": MplPath,
        "plot_electric_field_lines": plot_electric_field_lines,
        "draw_cylinder_3d": draw_cylinder_3d,
        "draw_plane_sheet_3d": draw_plane_sheet_3d,
        "draw_sphere_3d": draw_sphere_3d,
        "draw_cone_3d": draw_cone_3d,
        "draw_benzene_ring": draw_benzene_ring,
    }
    try:
        exec(cleaned, exec_globals, {})
        fig = plt.gcf()
        if not fig.get_axes():
            plt.close("all")
            return None, "Matplotlib code produced an empty figure with no axes."

        # Disable clipping on text labels inside off-axis schematic subplots so labels never cut off
        for ax in fig.get_axes():
            if not ax.axison:
                for t in ax.texts:
                    t.set_clip_on(False)

        layout_issues = _check_figure_text_quality(fig)
        fig.savefig(buf, format="png", dpi=300, bbox_inches="tight", pad_inches=0.40, facecolor="white")
        png_data = buf.getvalue()
        plt.close("all")

        if layout_issues:
            return png_data, "Auto-QA Layout Warning: " + "; ".join(layout_issues[:3])
        return png_data, None
    except Exception as e:
        plt.close("all")
        return None, f"Matplotlib execution error: {e}"


# ==========================================================
# AI 1: LEADER AI (MULTI-SUBJECT AUTONOMOUS SUPERVISOR & STRICT QA)
# ==========================================================
def leader_ai_create_plan(client, model_name, blocks, blueprint_prompt, min_score, log_fn=None):
    indexed_text = build_low_token_index(blocks)

    has_blueprint = bool(blueprint_prompt.strip())
    mode_rule = (
        "BLUEPRINT MODE ACTIVE: Follow the USER BLUEPRINT PROMPT strictly. "
        "Map EVERY requested diagram, graph, or table to its exact insert_after_id in the PDF. "
        "Do NOT add extra unrequested visuals."
        if has_blueprint
        else f"AUTONOMOUS MULTI-SUBJECT MODE (Physics / Chemistry / Maths / Science): Plan ONLY genuinely essential textbook diagrams, graphs, or comparison tables (necessity_score >= {min_score}/10). Avoid redundant duplicates."
    )

    system_prompt = f"""
You are the LEADER AI (Autonomous Academic Visual Director for Physics, Chemistry, Mathematics & Science).
CRITICAL RULES:
- Original PDF text, math fractions, powers, subscripts, and chemistry formulas are LOCKED verbatim and auto-formatted by the engine.
- NEVER create a "math", "text", or "mindmap" task.
- ONLY schedule visual tasks of type: "graph", "diagram", or "table".
{mode_rule}

For each visual, specify the exact Block ID ("insert_after_id") right below the matching topic/question,
and write a crystal-clear "command_for_worker" detailing every label, axis with units, 3D perspective shape, arrow, chemical structure, geometry mark, or table column.
For 3D cylinders/pillboxes/sheets/spheres/cones, explicitly specify using 3D perspective helpers (`draw_cylinder_3d`, `draw_plane_sheet_3d`, `draw_sphere_3d`, `draw_cone_3d`).
For electric field lines, explicitly specify `plot_electric_field_lines(...)`.

USER BLUEPRINT PROMPT:
{blueprint_prompt.strip() or "None"}

Return ONLY valid JSON:
{{
  "head_summary": "1-2 sentence English overview of the visual plan",
  "tasks": [
    {{
      "task_id": "T1",
      "task_type": "graph | diagram | table",
      "title": "Clear exam-ready title",
      "insert_after_id": "Exact Block ID like B14",
      "necessity_score": 9,
      "command_for_worker": "Detailed exact specifications for Worker AI."
    }}
  ]
}}
"""
    resp = generate_with_retry(
        client=client,
        model_name=model_name,
        contents=indexed_text,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            temperature=0.15,
        ),
        log_fn=log_fn,
    )
    return parse_json_safe(resp.text)


def leader_ai_verify_work(
    client,
    model_name,
    task,
    local_pdf_context,
    blueprint_prompt,
    worker_output,
    img_bytes=None,
    err_msg=None,
    log_fn=None,
):
    if err_msg:
        return {
            "status": "REJECTED",
            "quality_score": 3,
            "review_notes": f"Auto-QA / Technical error: {err_msg}",
            "fix_command": f"Fix this exact issue cleanly by adjusting coordinates, spacing, or code: {err_msg}",
        }

    system_prompt = """
You are the LEADER AI (Strict Autonomous QA Inspector for Physics, Chemistry, Maths & Science).
The user relies on you completely without manual checking — BE STRICT AND NEVER PASS SLOPPY DIAGRAMS!

Inspect the attached IMAGE carefully and REJECT (score <= 6) IMMEDIATELY if ANY of these defects exist:
1. **Flat 2D Box Defect:** Any 3D cylinder, Gaussian wire cylinder, Gaussian pillbox, cone, or sphere looks like a flat 2D rectangle/box without proper 3D elliptical ends -> REJECT and tell Worker AI to use `draw_cylinder_3d`, `draw_plane_sheet_3d`, `draw_sphere_3d`, or `draw_cone_3d`!
2. **Clipped / Cut-Off Text:** Any letter, title, formula, or label is cut off at the left/right/top/bottom border or tightly squished against an edge -> REJECT and command wider `xlim`/`ylim`!
3. **Overlapping Labels or Lines:** Any text overlaps another text, arrow, curve, or box border -> REJECT!
4. **Bad Electric Field Lines:** Lines look like concentric circles, straight crossing sticks, intersect each other, or lack arrows -> REJECT and command `plot_electric_field_lines(...)`!
5. **Scientific / Mathematical Errors:** Wrong arrow direction (e.g., E or dA wrong, dipole p pointing + to - instead of - to +), garbled symbols ("heta", "\\'"), wrong graph shape, wrong geometry/chemistry labels -> REJECT!

Decision Rule: ONLY approve (Score >= 8 -> "APPROVED") if the diagram is genuinely NCERT textbook-grade, crisp, balanced, and 100% scientifically accurate. Otherwise -> "REJECTED" with an exact, actionable "fix_command".

Return ONLY valid JSON:
{
  "status": "APPROVED" or "REJECTED",
  "quality_score": 1 to 10,
  "review_notes": "Short English review",
  "fix_command": "Exact fix instruction if REJECTED else 'Proceed to next task'"
}
"""
    review_text = (
        f"TASK: {task['title']} ({task['task_type']})\n"
        f"LEADER COMMAND: {task['command_for_worker']}\n"
        f"USER BLUEPRINT EXCERPT: {blueprint_prompt[:1000] if blueprint_prompt else 'None'}\n"
        f"ORIGINAL PDF SNIPPET:\n{local_pdf_context}\n\n"
        f"WORKER OUTPUT:\n{json.dumps(worker_output, ensure_ascii=False)[:3500]}"
    )

    contents = [review_text]
    if img_bytes:
        contents.append(types.Part.from_bytes(data=img_bytes, mime_type="image/png"))

    resp = generate_with_retry(
        client=client,
        model_name=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            temperature=0.1,
        ),
        log_fn=log_fn,
    )
    return parse_json_safe(resp.text)


# ==========================================================
# AI 2: WORKER AI (MULTI-SUBJECT NCERT-GRADE BUILDER)
# ==========================================================
def worker_ai_execute(client, model_name, task, context_text, prev_out=None, feedback=None, log_fn=None):
    ttype = task["task_type"]

    specs = {
        "graph": (
            '{"code": "Complete Python Matplotlib code using plt & np. Do NOT call plt.show() or savefig(). '
            'Use figsize=(7.8, 5.0), crisp fonts, clear axis labels with units, title with pad=12, light grid, annotations, and plt.tight_layout(). '
            'Add 20% extra margin on xlim and ylim so edge labels never clip; use plain Unicode symbols (θ, τ, ε₀, λ, σ, π, Δ, Ω, μ, ², ³, √, ×, →, ⇌) instead of raw LaTeX backslashes."}'
        ),
        "diagram": (
            '{"code": "Complete Python Matplotlib scientific diagram code for Physics/Chemistry/Maths/Science. '
            'PRE-LOADED 3D & NCERT HELPERS AVAILABLE DIRECTLY (ALWAYS USE THEM — NEVER DRAW FLAT 2D BOXES FOR 3D SHAPES!):\\n'
            '1) plot_electric_field_lines(ax, charges=[(x,y,q,lbl),...], xlim=(-3.2,3.2), ylim=(-2.6,2.6), color=\'#1D4ED8\', title=\'...\', neutral_point=(0,0,\'Neutral Point (E = 0)\') or None)\\n'
            '2) draw_cylinder_3d(ax, cx, cy, radius, length, orientation=\'vertical\'|\'horizontal\', edgecolor=\'#1D4ED8\', facecolor=\'#DBEAFE\', linestyle=\'--\') -> ALWAYS use for Infinite Wire Gaussian cylinder (vertical), Infinite Sheet Gaussian pillbox (horizontal), and Maths cylinders!\\n'
            '3) draw_plane_sheet_3d(ax, cx, cy, width=1.35, height=3.8, skew_y=0.52, charge_sign=\'+\') -> ALWAYS use for Infinite Charged Plane Sheet (pair with horizontal draw_cylinder_3d pillbox piercing through cx, cy)!\\n'
            '4) draw_sphere_3d(ax, cx, cy, radius, edgecolor=..., facecolor=..., linestyle=...) -> use for spherical shells / 3D spheres.\\n'
            '5) draw_cone_3d(ax, cx, y_base, radius, height) -> use for Maths cones.\\n'
            '6) draw_benzene_ring(ax, cx, cy, radius=0.9, aromatic_circle=True) -> returns 6 vertex coords for Chemistry organic rings.\\n'
            'LAYOUT RULES: For 2-panel figures use figsize=(11.0, 4.8) with plt.subplots_adjust(wspace=0.28). Always set generous xlim and ylim (at least 25% padding beyond outermost label) so NO text ever clips or overlaps! Use plain Unicode symbols (θ, τ, ε₀, λ, σ, π, Δ, Ω, μ, ², ³, √, ×, ⊥, →, ⇌) and never raw LaTeX backslashes. Do NOT call plt.show() or savefig()."}'
        ),
        "table": (
            '{"rows": [["Header 1", "Header 2"], ["Value 1", "Value 2"]]}\n'
            'RULE: Use clean Unicode symbols (×, ², ³, ⁿ, √, α, β, ε₀, λ, σ, Δ, Ω, →, ⇌, ≠, −) instead of raw ASCII.'
        ),
    }

    system_prompt = (
        "You are WORKER AI (Precision Multi-Subject NCERT Visual Builder for Physics, Chemistry, Maths & Science). "
        "Follow LEADER AI's command strictly using ONLY the provided context. "
        f"Return ONLY valid JSON matching:\n{specs.get(ttype, specs['diagram'])}"
    )

    user_content = f"RELEVANT PDF CONTEXT:\n{context_text}\n\nLEADER COMMAND:\n{task['title']}: {task['command_for_worker']}"
    if feedback:
        user_content += (
            f"\n\nPREVIOUS ATTEMPT REJECTED BY LEADER AI!\n"
            f"Previous Output: {json.dumps(prev_out, ensure_ascii=False)[:2800]}\n"
            f"LEADER FIX COMMAND: {feedback}"
        )

    resp = generate_with_retry(
        client=client,
        model_name=model_name,
        contents=user_content,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            temperature=0.2,
        ),
        log_fn=log_fn,
    )
    return parse_json_safe(resp.text)


# --- Background Pipeline ---
def run_2ai_pipeline(job_id: str, pdf_bytes: bytes, pdf_name: str, cfg: dict):
    job = JOBS[job_id]

    def log(role: str, msg: str):
        job["logs"].append({"role": role, "msg": msg})

    try:
        head_client = genai.Client(api_key=cfg["head_api_key"])
        worker_client = genai.Client(api_key=cfg["worker_api_key"] or cfg["head_api_key"])
        cfg["head_api_key"] = ""
        cfg["worker_api_key"] = ""

        job["current_step"] = "Extracting PDF layout, bold weights & bullets..."
        job["progress"] = 8
        blocks, layout = extract_document_from_pdf(pdf_bytes)

        blocks, edit_stats = apply_strict_text_edits(blocks, cfg["custom_prompt"])
        clean_blueprint = strip_strict_edit_tags(cfg["custom_prompt"])
        layout["word_count"] = sum(len(b["text"].split()) for b in blocks)

        job["blocks"] = blocks
        job["layout"] = layout
        if edit_stats["active"]:
            log(
                "SYS",
                f"Strict Text Edit Commands Applied: {edit_stats['deleted']} removed, "
                f"{edit_stats['replaced']} replaced, {edit_stats['added']} added | "
                f"{len(blocks)} paragraphs ({layout['word_count']} words) locked.",
            )
        else:
            log(
                "SYS",
                f"100% Original Content Locked ({len(blocks)} paragraphs, {layout['word_count']} words — Zero text edits) | "
                f"{layout['bold_head_count']} bold headings | {layout['bullet_count']} bullets.",
            )

        job["current_step"] = "Leader AI is planning diagrams, graphs & tables..."
        job["progress"] = 16
        plan = leader_ai_create_plan(
            head_client,
            cfg["head_model"],
            blocks,
            clean_blueprint,
            cfg["min_score"],
            log_fn=log,
        )
        tasks = [t for t in plan.get("tasks", []) if t.get("task_type") in ("graph", "diagram", "table")]
        log("LEADER", f"Visual Plan ready: {plan.get('head_summary', '')} ({len(tasks)} visuals scheduled)")

        total = max(len(tasks), 1)
        visuals = []

        for idx, task in enumerate(tasks):
            ttype = task["task_type"]
            job["progress"] = int(20 + (idx / total) * 76)
            job["current_step"] = f"Visual {idx+1}/{total}: {task['title']}"
            log("LEADER", f"Task {idx+1}: {task['title']} ({ttype.upper()}) -> {task['command_for_worker']}")

            context_text = get_local_context(blocks, task.get("insert_after_id", ""), window=5)

            prev_out, feedback, best = None, None, None
            max_tries = cfg["max_retries"] + 1
            for attempt in range(1, max_tries + 1):
                log("WORKER", f"Attempt {attempt} ({task['title']}) — rendering 3D/HD visual...")
                img_bytes, err_msg = None, None
                try:
                    w_out = worker_ai_execute(
                        worker_client,
                        cfg["worker_model"],
                        task,
                        context_text,
                        prev_out,
                        feedback,
                        log_fn=log,
                    )
                    if ttype in ("graph", "diagram"):
                        img_bytes, err_msg = render_matplotlib_figure(w_out.get("code", ""))
                    elif ttype == "table":
                        if not isinstance(w_out.get("rows"), list) or len(w_out["rows"]) < 2:
                            err_msg = "Table rows are empty or invalid."
                except Exception as e:
                    w_out = {}
                    err_msg = f"Worker error: {e}"

                time.sleep(1.0)

                review = leader_ai_verify_work(
                    head_client,
                    cfg["head_model"],
                    task,
                    context_text,
                    clean_blueprint,
                    w_out,
                    img_bytes=img_bytes,
                    err_msg=err_msg,
                    log_fn=log,
                )
                q_score = review.get("quality_score", 0)
                status = review.get("status", "REJECTED")
                notes = review.get("review_notes", "")

                # Keep highest-scoring renderable result as fallback if all retries exhaust
                if (ttype == "table" and not err_msg) or (img_bytes is not None):
                    if best is None or q_score >= best["score"]:
                        best = {
                            "worker_out": w_out,
                            "img_bytes": img_bytes,
                            "score": q_score,
                        }

                if status == "APPROVED":
                    log("LEADER", f"APPROVED ({q_score}/10) — {notes}")
                    break
                else:
                    fix_cmd = review.get("fix_command", "Fix layout, 3D geometry, or clipping issues cleanly.")
                    log("LEADER", f"REJECTED ({q_score}/10) — {notes} | Fix Command: {fix_cmd}")
                    prev_out, feedback = w_out, fix_cmd
                    time.sleep(1.2)

            if best:
                visuals.append(
                    {
                        "id": f"V{idx}",
                        "task_type": ttype,
                        "title": task["title"],
                        "insert_after_id": task["insert_after_id"],
                        "quality_score": best["score"],
                        "rows": best["worker_out"].get("rows", []) if ttype == "table" else None,
                        "img_bytes": best["img_bytes"],
                    }
                )

            time.sleep(0.8)

        log(
            "SYS",
            f"All Visuals Verified: {len(visuals)} ready | {len(blocks)} paragraphs locked. "
            f"Attach optional Mind Map pic(s) and tap Save Final PDF.",
        )
        job["visuals"] = visuals
        job["pdf_name"] = pdf_name
        job["progress"] = 100
        job["current_step"] = "Ready! Review visuals, add Mind Map pic (optional) & Save PDF."
        job["status"] = "ready_for_review"

    except Exception as e:
        job["status"] = "error"
        job["current_step"] = f"Error: {e}"
        log("SYS", f"Fatal Error: {e}")


# ==========================================================
# MULTI-SUBJECT ZERO-AI TEXTBOOK BEAUTIFIER (Physics + Chemistry + Maths + Science)
# ==========================================================
SUB_QUALIFIERS = (
    r"axial|equatorial|eq|outside|inside|surface|max|min|net|total|tot|"
    r"air|med|vac|vacuum|enclosed|enc|curved|ends|square|sphere|cube|ring|"
    r"wire|sheet|shell|in|out|between|centre|center|perp|parallel|rms|avg|"
    r"eff|ext|int|ind|res|final|initial|init|cell|cathode|anode|std|obs|cal|"
    r"\+q|-q|−q|\+Q|-Q|−Q"
)

_CHEM_ELEM = r"(?:He|Li|Be|Ne|Na|Mg|Al|Si|Cl|Ar|Ca|Sc|Ti|Cr|Mn|Fe|Co|Ni|Cu|Zn|Ga|Ge|As|Se|Br|Kr|Rb|Sr|Ag|Cd|Sn|Sb|Te|Xe|Cs|Ba|Pt|Au|Hg|Pb|Bi|H|B|C|N|O|F|P|S|K|V|I|U)"
_CHEM_UNIT = rf"(?:{_CHEM_ELEM}\d*|\((?:{_CHEM_ELEM}\d*)+\)\d+)"
_CHEM_COMPOUND_RE = re.compile(rf"\b(\d{{0,2}})((?:{_CHEM_UNIT}){{2,}})(?=\b|[\^\+\-\s,\.;:\)\]])")
_CHEM_DIATOMIC_RE = re.compile(r"\b(\d{0,2})(H2|O2|O3|N2|Cl2|Br2|I2|S8|P4)\b")


def _chem_sub_replace(m):
    coeff, formula = m.group(1), m.group(2)
    if not re.search(r"\d", formula):
        return m.group(0)
    formula_sub = re.sub(r"(?<=[A-Za-z\)])(\d+)", r"⟪SUB:\1⟫", formula)
    return f"{coeff}{formula_sub}"


def _chem_diatomic_replace(m):
    coeff, mol = m.group(1), m.group(2)
    mol_sub = re.sub(r"(?<=[A-Za-z])(\d+)", r"⟪SUB:\1⟫", mol)
    return f"{coeff}{mol_sub}"


def _is_balanced_wrapped(s: str, open_c="(", close_c=")") -> bool:
    if not (s.startswith(open_c) and s.endswith(close_c)):
        return False
    depth = 0
    for i, ch in enumerate(s):
        if ch == open_c:
            depth += 1
        elif ch == close_c:
            depth -= 1
        if depth == 0 and i < len(s) - 1:
            return False
    return depth == 0


def _strip_outer_parens(s: str) -> str:
    s = s.strip()
    while _is_balanced_wrapped(s, "(", ")"):
        s = s[1:-1].strip()
    return s


def _pre_tag_subscripts(text: str) -> str:
    """Tag Chemistry, Physics & Maths subscripts BEFORE star-collapse."""
    s = text

    # 1. Chemical formulas & balanced stoichiometry (H2SO4, 2H2O, Ca(OH)2, Fe2O3, CH3COOH, O2, etc.)
    s = _CHEM_COMPOUND_RE.sub(_chem_sub_replace, s)
    s = _CHEM_DIATOMIC_RE.sub(_chem_diatomic_replace, s)
    s = re.sub(r"\b(SO|CO|NO|PO|NH|Cr2O|MnO)(\d)\^([0-9]*[+\-])", r"\1⟪SUB:\2⟫^\3", s)

    # 2. Physics / Chemistry / Maths label parens: E(axial), d(perp), q(enclosed), E(+q), E(cell)
    def _paren_sub(m):
        sym, qual = m.group(1), m.group(2)
        if qual.lower() == "perp":
            q = "⊥"
        elif qual.lower() == "parallel":
            q = "∥"
        else:
            q = qual.replace("-", "−")
        return f"{sym}⟪SUB:{q}⟫"

    s = re.sub(rf"\b([A-Za-zΦτλσρεμ])\s*\(({SUB_QUALIFIERS})\)", _paren_sub, s)
    # 3. Underscore subscripts: E_axial, q_enc, a_n, S_n, T_n, log_10, K_p, K_c, pK_a
    s = re.sub(rf"\b([A-Za-zΦτλσρεμ]{{1,3}})_({SUB_QUALIFIERS}|[0-9a-zA-Z]{{1,4}})\b", r"\1⟪SUB:\2⟫", s)
    # 4. Numeric subscripts for standard Physics & Maths symbols
    s = re.sub(r"(ε|Φ|μ)([012])", r"\1⟪SUB:\2⟫", s)
    s = re.sub(r"\b([qFErRVBICTm])(\d{1,2})\b", r"\1⟪SUB:\2⟫", s)
    s = re.sub(r"([a-zA-Z]\u0302)(\d{1,2})\b", r"\1⟪SUB:\2⟫", s)
    # 5. Electron & proton mass
    s = re.sub(r"\bme(\s*=)", r"m⟪SUB:e⟫\1", s)
    s = re.sub(r"\bmp(\s*=)", r"m⟪SUB:p⟫\1", s)
    return s


def _smart_star_replace(text: str) -> str:
    """
    Textbook multiplication rule:
    - Two digits / variable*digit -> ' × '
    - Anything * trig/log/differential -> single space
    - Number * variable, variable * variable, constant * variable -> NO multiply sign (2q², ne, 4kq₁q₂, 2πrl)
    """
    pat = re.compile(r"([0-9A-Za-z\)\]\|επλσρΦτθαβγ²³ⁿ⟫])\s*\*\s*([0-9A-Za-z\(\[\|επλσρΦτθαβγ√⟪])")

    def _repl(m):
        left_ch, right_ch = m.group(1), m.group(2)
        after = text[m.start(2) : m.start(2) + 6]
        if re.match(r"^(?:sin|cos|tan|cot|sec|cosec|log|ln|dV|dA|dx|dy|dt|dl)\b", after):
            return f"{left_ch} {right_ch}"
        if right_ch.isdigit():
            return f"{left_ch} × {right_ch}"
        return f"{left_ch}{right_ch}"

    prev = None
    while prev != text:
        prev = text
        text = pat.sub(_repl, text)
    return text


def _is_math_side(tok: str) -> bool:
    s = tok.strip()
    if not s or "http" in s.lower() or "www." in s.lower():
        return False
    inner = _strip_outer_parens(s)
    if _is_balanced_wrapped(inner, "[", "]"):
        inner = inner[1:-1].strip()
    inner_clean = re.sub(r"⟪(?:PH\d+|SUB:[^⟫]+)⟫", "", inner).strip()
    if not inner_clean and "⟪" not in inner:
        return False
    words = re.findall(r"\b[A-Za-z]{3,}\b", inner_clean)
    allowed_words = {
        "sin", "cos", "tan", "cot", "sec", "cosec", "log", "ln", "exp", "sqrt",
        "HCF", "LCM", "Sum", "Prod", "cap",
    }
    if any(w not in allowed_words and w.lower() not in allowed_words for w in words):
        return False
    if re.search(r"[0-9\+\-\×\*\^=επλσρΦτθαβγ√²³ⁿ\|]|⟪(?:PH\d+|SUB:[^⟫]+)⟫", inner):
        return True
    if re.fullmatch(r"[A-Za-z](?:[0-9]|_[a-zA-Z0-9]+)?", inner_clean):
        return True
    return False


def _finalize_scripts(piece: str) -> str:
    s = _safe_html(piece)
    s = re.sub(r"⟪SUB:([^⟫]+)⟫", r"<sub>\1</sub>", s)
    s = re.sub(r"\^\(([^()]+)\)", r"<sup>\1</sup>", s)
    s = re.sub(r"\^([+\-]?\d+[+\-]?|[a-zA-Z])", r"<sup>\1</sup>", s)
    return s


def format_math_html(raw_text: str) -> str:
    text = _XML_CTRL_RE.sub("", str(raw_text or ""))
    placeholders = {}

    def _save_ph(val: str) -> str:
        key = f"?PH{len(placeholders)}?"
        placeholders[key] = val
        return key

    text = re.sub(r"<<PH_?\d+>>|?PH\d+?", lambda m: _save_ph(_safe_html(m.group(0))), text)
    text = re.sub(r"https?://[^\s\]]+", lambda m: _save_ph(_safe_html(m.group(0))), text)
    text = re.sub(r"\b\d+/\d+/\d+\b", lambda m: _save_ph(_safe_html(m.group(0))), text)

    text = re.sub(r"(?<![A-Za-z])([24])n(?|?)", r"\1?\2", text)
    text = re.sub(r"\bpi\b", "?", text)
    text = re.sub(r"\bphi\b", "?", text, flags=re.IGNORECASE)

    text = re.sub(
        r"\b(?:N/C|C/m(?:\^[23]|?|?)?|J/s|m/s(?:\^2|?)?|V/m|A/m|W/m(?:\^2|?)?|N/m|kg/m(?:\^3|?)?|mol/L|g/mol|kJ/mol|J/K)\b",
        lambda m: _save_ph(_finalize_scripts(m.group(0))),
        text,
    )
    text = re.sub(
        r"\^\(([^()]+)\)",
        lambda m: _save_ph(f"<sup>{_safe_html(m.group(1))}</sup>"),
        text,
    )
    text = text.replace("<->", "?").replace(" -> ", " ? ")
    text = re.sub(r"\b([a-zA-Z])(\d{1,2})?-cap\b", lambda m: f"{m.group(1)}\u0302{m.group(2) or ''}", text)
    text = re.sub(r"\b([a-zA-Z])'-cap\b", lambda m: f"{m.group(1)}\u0302'", text)

    text = _pre_tag_subscripts(text)
    text = _smart_star_replace(text)

    tag_or_tok = r"(?:?(?:PH\d+|SUB:[^?]+)?)"
    simple_tok = rf"(?:[+\-??]?(?:\|[^\|]+\|(?:[\^0-9a-zA-Z]|{tag_or_tok})*|\d+(?:\.\d+)?(?:\s*(?:N|C|m|cm|mm|s|J|V|kg|g|mol|?C|?C)\b)?|[A-Za-z?????????????\u0302]+)(?:[0-9A-Za-z????????????????\u0302'\^]|{tag_or_tok})*)"
    sqrt_tok = r"(?:?\((?:[^\(\)]|\([^\(\)]*\))+\))"
    paren_tok = rf"(?:\((?:[^\(\)]|\([^\(\)]*\))+\)(?:\^[0-9a-zA-Z]+|{tag_or_tok})?)"
    side = rf"(?:{sqrt_tok}|{paren_tok}|{simple_tok}(?:\s*?\s*(?:{sqrt_tok}|{paren_tok}|{simple_tok}))*)"
    frac_re = re.compile(rf"(?<![A-Za-z0-9_/.])({side})\s*/\s*({side})(?![A-Za-z0-9_/.])")

    def _replace_frac(m):
        full = m.group(0)
        num = m.group(1).strip()
        den = m.group(2).strip()
        trail = ""
        while den and den[-1] in ".,;:!?":
            trail = den[-1] + trail
            den = den[:-1]
        if not num or not den or not (_is_math_side(num) and _is_math_side(den)):
            return full
        num_clean = (
            num
            if re.search(r"\)(?:\^[0-9a-zA-Z]+|?PH\d+?)$", num) or num.startswith("?(")
            else _strip_outer_parens(num)
        )
        den_clean = (
            den
            if re.search(r"\)(?:\^[0-9a-zA-Z]+|?PH\d+?)$", den) or den.startswith("?(")
            else _strip_outer_parens(den)
        )
        frac_html = (
            f'<span class="frac">'
            f'<span class="f-num">{_finalize_scripts(num_clean)}</span>'
            f'<span class="f-den">{_finalize_scripts(den_clean)}</span>'
            f"</span>"
        )
        return _save_ph(frac_html) + trail

    text = frac_re.sub(_replace_frac, text)
    out = _finalize_scripts(text)
    for _ in range(6):
        changed = False
        for k, v in placeholders.items():
            if k in out:
                out = out.replace(k, v)
                changed = True
        if not changed:
            break
    return out


# ==========================================================
# DIRECT PRINT-READY PDF BUILDER (Edge/Chrome CSS + PyMuPDF Fallback)
# ==========================================================
def _img_size_px(img_bytes: bytes):
    try:
        if img_bytes[:8] == b"\x89PNG\r\n\x1a\n":
            w, h = struct.unpack(">II", img_bytes[16:24])
            if w > 0 and h > 0:
                return float(w), float(h)
        pix = fitz.Pixmap(img_bytes)
        w, h = float(pix.width), float(pix.height)
        pix = None
        if w > 0 and h > 0:
            return w, h
    except Exception:
        pass
    return 1500.0, 1000.0


def _fit_image_pt(img_bytes: bytes, max_w: float, max_h: float):
    px_w, px_h = _img_size_px(img_bytes)
    scale = min(max_w / max(px_w, 1.0), max_h / max(px_h, 1.0))
    return max(40.0, round(px_w * scale, 1)), max(40.0, round(px_h * scale, 1))


def _find_headless_browser():
    candidates = [
        shutil.which("msedge"),
        shutil.which("chrome"),
        shutil.which("chromium"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for p in candidates:
        if p and os.path.exists(p):
            return p
    return None


def _runs_to_html(runs: list) -> str:
    parts = []
    for r in runs:
        raw = r.get("text", "")
        if not raw:
            continue
        txt = format_math_html(raw)
        fam = "'DocSerif', serif" if r.get("serif", False) else "'DocSans', sans-serif"
        sz = max(8.5, min(24.0, round(float(r.get("size", 10.5)) * 2.0) / 2.0))
        styles = [f"font-family:{fam}", f"font-size:{sz:.1f}pt"]
        if r.get("bold"):
            styles.append("font-weight:bold")
        if r.get("italic"):
            styles.append("font-style:italic")
        col = r.get("color", (0, 0, 0))
        if isinstance(col, (list, tuple)) and len(col) == 3 and col != (0, 0, 0):
            styles.append(f"color:rgb({int(col[0])},{int(col[1])},{int(col[2])})")
        parts.append(f'<span style="{";".join(styles)}">{txt}</span>')
    return "".join(parts)


def _visual_to_html(vis: dict, tmpdir: str, img_idx: int, usable_w: float, usable_h: float) -> str:
    if vis["task_type"] == "table" and vis.get("rows"):
        rows = [r for r in vis["rows"] if isinstance(r, list) and len(r) > 0]
        if not rows:
            return ""
        num_cols = max(len(r) for r in rows)
        if num_cols == 5:
            pcts = [17, 14, 13, 14, 42]
        elif num_cols == 4:
            pcts = [22, 26, 22, 30]
        elif num_cols == 3:
            pcts = [25, 35, 40]
        else:
            eq = int(100 / max(num_cols, 1))
            pcts = [eq] * num_cols

        title_esc = _safe_html(vis.get("title", "Summary Table"))
        html_rows = []
        for r_i, row in enumerate(rows):
            tag = "th" if r_i == 0 else "td"
            cells = []
            for c_i in range(num_cols):
                val = clean_ascii_math_for_table(row[c_i]) if c_i < len(row) else ""
                w_attr = f' style="width:{pcts[c_i]}%;"' if r_i == 0 and c_i < len(pcts) else ""
                cell_html = _safe_html(val) if r_i == 0 else format_math_html(val)
                cells.append(f"<{tag}{w_attr}>{cell_html}</{tag}>")
            html_rows.append(f"<tr>{''.join(cells)}</tr>")

        return (
            f'<div class="tbl-wrap">'
            f'<div class="tbl-title">{title_esc}</div>'
            f'<table class="visual-tbl">{"".join(html_rows)}</table>'
            f"</div>"
        )

    if vis.get("img_bytes"):
        fname = f"vis_{img_idx}.png"
        with open(os.path.join(tmpdir, fname), "wb") as f:
            f.write(vis["img_bytes"])
        w_pt, h_pt = _fit_image_pt(vis["img_bytes"], usable_w * 0.90, usable_h * 0.54)
        cap = _safe_html(f"{vis['task_type'].capitalize()}: {vis.get('title', '')}")
        return (
            f'<div class="vis-box">'
            f'<img src="{fname}" style="width:{w_pt}pt; height:{h_pt}pt;" />'
            f'<div class="vis-cap">{cap}</div>'
            f"</div>"
        )
    return ""


def build_final_pdf_bytes(
    job: dict,
    selected_visual_ids: List[str],
    custom_mindmap_b64_list: List[str],
) -> bytes:
    layout = job.get("layout", {})
    page_w = float(layout.get("page_w", 595.0))
    page_h = float(layout.get("page_h", 842.0))
    left_m = float(layout.get("left_margin", 22.0))
    right_m = float(layout.get("right_margin", 22.0))
    top_m = float(layout.get("top_margin", 24.0))
    bottom_m = float(layout.get("bottom_margin", 24.0))
    base_left = float(layout.get("base_left", left_m))
    usable_w = max(360.0, page_w - left_m - right_m)
    usable_h = max(500.0, page_h - top_m - bottom_m)

    selected_set = set(selected_visual_ids)
    vis_by_block = {}
    placed_visual_ids = set()
    for v in job["visuals"]:
        if v["id"] in selected_set:
            vis_by_block.setdefault(v["insert_after_id"], []).append(v)

    tmpdir = tempfile.mkdtemp(prefix="notes_pdf_")
    story = None
    archive = None
    writer = None

    try:
        mpl_ttf_dir = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
        font_files = [
            "DejaVuSerif.ttf",
            "DejaVuSerif-Bold.ttf",
            "DejaVuSerif-Italic.ttf",
            "DejaVuSerif-BoldItalic.ttf",
            "DejaVuSans.ttf",
            "DejaVuSans-Bold.ttf",
            "DejaVuSans-Oblique.ttf",
            "DejaVuSans-BoldOblique.ttf",
        ]
        for ff in font_files:
            src = os.path.join(mpl_ttf_dir, ff)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(tmpdir, ff))

        css = f"""
@page {{
    size: {page_w:.1f}pt {page_h:.1f}pt;
    margin: {top_m:.1f}pt {right_m:.1f}pt {bottom_m:.1f}pt {left_m:.1f}pt;
}}
@font-face {{ font-family: 'DocSerif'; src: url('DejaVuSerif.ttf'); font-weight: normal; font-style: normal; }}
@font-face {{ font-family: 'DocSerif'; src: url('DejaVuSerif-Bold.ttf'); font-weight: bold; font-style: normal; }}
@font-face {{ font-family: 'DocSerif'; src: url('DejaVuSerif-Italic.ttf'); font-weight: normal; font-style: italic; }}
@font-face {{ font-family: 'DocSerif'; src: url('DejaVuSerif-BoldItalic.ttf'); font-weight: bold; font-style: italic; }}
@font-face {{ font-family: 'DocSans'; src: url('DejaVuSans.ttf'); font-weight: normal; font-style: normal; }}
@font-face {{ font-family: 'DocSans'; src: url('DejaVuSans-Bold.ttf'); font-weight: bold; font-style: normal; }}
@font-face {{ font-family: 'DocSans'; src: url('DejaVuSans-Oblique.ttf'); font-weight: normal; font-style: italic; }}
@font-face {{ font-family: 'DocSans'; src: url('DejaVuSans-BoldOblique.ttf'); font-weight: bold; font-style: italic; }}

body {{
    margin: 0;
    padding: 0;
    font-family: 'DocSerif', serif;
    font-size: 10.5pt;
    color: #000000;
    line-height: 1.32;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
}}
p {{
    margin: 0;
    padding: 0;
}}
sup, sub {{
    font-size: 72%;
    line-height: 0;
    position: relative;
    vertical-align: baseline;
}}
sup {{ top: -0.45em; }}
sub {{ bottom: -0.22em; }}
.frac {{
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    vertical-align: middle;
    margin: 1pt 2pt;
    line-height: 1.08;
    font-size: 88%;
}}
.frac .f-num {{
    display: block;
    padding: 0 2.5pt 1pt 2.5pt;
    border-bottom: 0.75pt solid currentColor;
    text-align: center;
}}
.frac .f-den {{
    display: block;
    padding: 1pt 2.5pt 0 2.5pt;
    text-align: center;
}}
.tbl-wrap {{
    margin-top: 8pt;
    margin-bottom: 8pt;
    page-break-inside: avoid;
    break-inside: avoid;
}}
.tbl-title {{
    font-family: 'DocSans', sans-serif;
    font-size: 10.5pt;
    font-weight: bold;
    color: #1E3A8A;
    margin-bottom: 3.5pt;
    page-break-after: avoid;
    break-after: avoid;
}}
table.visual-tbl {{
    width: 100%;
    border-collapse: collapse;
    font-size: 9pt;
    line-height: 1.28;
}}
table.visual-tbl th, table.visual-tbl td {{
    border: 0.6pt solid #94A3B8;
    padding: 4pt 5pt;
    text-align: left;
    vertical-align: top;
}}
table.visual-tbl th {{
    background-color: #D9E2F3;
    font-family: 'DocSans', sans-serif;
    font-weight: bold;
    color: #0F172A;
}}
.vis-box {{
    text-align: center;
    margin-top: 8pt;
    margin-bottom: 9pt;
    page-break-inside: avoid;
    break-inside: avoid;
}}
.vis-cap {{
    font-family: 'DocSans', sans-serif;
    font-size: 9pt;
    font-style: italic;
    color: #475569;
    margin-top: 3pt;
}}
.mindmap-page {{
    page-break-before: always;
    break-before: page;
    text-align: center;
}}
.mindmap-heading {{
    font-family: 'DocSans', sans-serif;
    font-size: 14pt;
    font-weight: bold;
    color: #0F172A;
    margin-bottom: 8pt;
}}
"""

        body_parts = []
        img_counter = 0

        for b in job["blocks"]:
            bid = b["id"]
            text = b["text"]
            max_sz = float(b.get("max_size", 10.5))
            all_bold = bool(b.get("is_all_bold", False))
            sb_pt = float(b.get("space_before_pt", 0.0))

            p_styles = []
            if b.get("is_centered"):
                p_styles.append("text-align:center")
            else:
                first_x0 = float(b.get("first_x0", base_left))
                wrap_x0 = float(b.get("wrap_x0", first_x0))
                if b.get("has_bullet") and b.get("bullet_x0") is not None:
                    b_rel = max(0.0, float(b["bullet_x0"]) - base_left)
                    w_rel = max(b_rel + 10.0, wrap_x0 - base_left)
                    p_styles.append(f"margin-left:{w_rel:.1f}pt")
                    p_styles.append(f"text-indent:{b_rel - w_rel:.1f}pt")
                elif wrap_x0 > first_x0 + 3.0:
                    f_rel = max(0.0, first_x0 - base_left)
                    w_rel = max(f_rel + 10.0, wrap_x0 - base_left)
                    p_styles.append(f"margin-left:{w_rel:.1f}pt")
                    p_styles.append(f"text-indent:{f_rel - w_rel:.1f}pt")
                elif first_x0 > base_left + 4.0:
                    p_styles.append(f"margin-left:{first_x0 - base_left:.1f}pt")

            if max_sz >= 13.5 or re.match(r"^(CHAPTER\s+\d+|CLASS\s+\d+)", text, re.IGNORECASE):
                mt = 0.0 if bid == "B0" else max(sb_pt, 10.0)
                p_styles.append(f"margin-top:{mt:.1f}pt")
                p_styles.append("margin-bottom:4pt")
                p_styles.append("page-break-after:avoid")
            elif all_bold or max_sz >= 11.8:
                p_styles.append(f"margin-top:{max(sb_pt, 6.5):.1f}pt")
                p_styles.append("margin-bottom:2.5pt")
                p_styles.append("page-break-after:avoid")
            else:
                p_styles.append(f"margin-top:{min(sb_pt, 3.0):.1f}pt")
                p_styles.append("margin-bottom:2.4pt")

            bullet_html = ""
            if b.get("has_bullet"):
                bullet_html = '<span style="font-family:\'DocSans\',sans-serif;font-weight:bold;">&#8226;&nbsp;&nbsp;</span>'

            inner_html = _runs_to_html(b["runs"])
            body_parts.append(f'<p style="{";".join(p_styles)}">{bullet_html}{inner_html}</p>')

            if bid in vis_by_block:
                for vis in vis_by_block[bid]:
                    body_parts.append(_visual_to_html(vis, tmpdir, img_counter, usable_w, usable_h))
                    img_counter += 1
                    placed_visual_ids.add(vis["id"])

        for v in job["visuals"]:
            if v["id"] in selected_set and v["id"] not in placed_visual_ids:
                body_parts.append(_visual_to_html(v, tmpdir, img_counter, usable_w, usable_h))
                img_counter += 1

        valid_mm = [m for m in (custom_mindmap_b64_list or []) if isinstance(m, str) and m.strip()]
        for m_i, b64_str in enumerate(valid_mm):
            try:
                mm_bytes = base64.b64decode(b64_str)
            except Exception:
                continue
            ext = ".jpg" if mm_bytes[:2] == b"\xff\xd8" else ".png"
            mm_fname = f"custom_mm_{m_i}{ext}"
            with open(os.path.join(tmpdir, mm_fname), "wb") as f:
                f.write(mm_bytes)
            mw, mh = _fit_image_pt(mm_bytes, usable_w * 0.98, usable_h * 0.88)
            heading = (
                f"Mind Map ({m_i + 1} of {len(valid_mm)})"
                if len(valid_mm) > 1
                else "Master Revision Mind Map"
            )
            body_parts.append(
                f'<div class="mindmap-page">'
                f'<div class="mindmap-heading">{heading}</div>'
                f'<img src="{mm_fname}" style="width:{mw}pt; height:{mh}pt;" />'
                f"</div>"
            )

        full_html = (
            f"<!DOCTYPE html><html><head><meta charset='utf-8'>"
            f"<style>{css}</style></head><body>{''.join(body_parts)}</body></html>"
        )
        out_pdf_path = os.path.join(tmpdir, "output.pdf")

        browser = _find_headless_browser()
        if browser:
            html_path = os.path.join(tmpdir, "index.html")
            with open(html_path, "w", encoding="utf-8") as hf:
                hf.write(full_html)
            file_uri = FsPath(html_path).as_uri()
            for headless_flag in ("--headless=new", "--headless"):
                try:
                    subprocess.run(
                        [
                            browser,
                            headless_flag,
                            "--disable-gpu",
                            "--no-sandbox",
                            "--disable-dev-shm-usage",
                            "--no-pdf-header-footer",
                            "--allow-file-access-from-files",
                            f"--print-to-pdf={out_pdf_path}",
                            file_uri,
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=75,
                        check=False,
                    )
                    if os.path.exists(out_pdf_path) and os.path.getsize(out_pdf_path) > 1024:
                        with open(out_pdf_path, "rb") as f:
                            return f.read()
                except Exception:
                    pass

        archive = fitz.Archive(tmpdir)
        story = fitz.Story(html=full_html, user_css=css, archive=archive)
        mediabox = fitz.Rect(0, 0, page_w, page_h)
        where = fitz.Rect(left_m, top_m, page_w - right_m, page_h - bottom_m)
        writer = fitz.DocumentWriter(out_pdf_path)
        more = 1
        page_guard = 0
        while more and page_guard < 160:
            dev = writer.begin_page(mediabox)
            more, _ = story.place(where)
            story.draw(dev)
            writer.end_page()
            page_guard += 1
        writer.close()
        writer = None

        with open(out_pdf_path, "rb") as f:
            return f.read()
    finally:
        story = None
        archive = None
        writer = None
        gc.collect()
        shutil.rmtree(tmpdir, ignore_errors=True)


# --- API Endpoints ---
@app.get("/")
def root():
    return {"status": "ok", "message": "2-AI Notes Studio PDF API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/start-job")
async def start_job(
    background_tasks: BackgroundTasks,
    pdf: UploadFile = File(...),
    head_api_key: str = Form(...),
    worker_api_key: str = Form(""),
    head_model: str = Form("gemini-3.5-flash-lite"),
    worker_model: str = Form("gemini-3.5-flash-lite"),
    custom_prompt: str = Form(""),
    min_score: int = Form(8),
    max_retries: int = Form(2),
):
    pdf_bytes = await pdf.read()
    job_id = uuid.uuid4().hex[:10]
    JOBS[job_id] = {
        "status": "running",
        "progress": 0,
        "current_step": "Initializing 2-AI PDF Studio...",
        "logs": [],
        "blocks": [],
        "layout": {},
        "visuals": [],
        "pdf_name": pdf.filename or "notes.pdf",
    }
    cfg = {
        "head_api_key": head_api_key.strip(),
        "worker_api_key": worker_api_key.strip(),
        "head_model": head_model,
        "worker_model": worker_model,
        "custom_prompt": custom_prompt,
        "min_score": min_score,
        "max_retries": max_retries,
    }
    background_tasks.add_task(run_2ai_pipeline, job_id, pdf_bytes, pdf.filename or "notes.pdf", cfg)
    return {"job_id": job_id}


@app.get("/api/job-status/{job_id}")
def job_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    job = JOBS[job_id]
    resp = {
        "status": job["status"],
        "progress": job["progress"],
        "current_step": job["current_step"],
        "logs": job["logs"],
        "word_count": job.get("layout", {}).get("word_count", 0),
        "visuals": [],
    }
    if job["status"] == "ready_for_review":
        for v in job["visuals"]:
            resp["visuals"].append(
                {
                    "id": v["id"],
                    "task_type": v["task_type"],
                    "title": v["title"],
                    "quality_score": v["quality_score"],
                    "rows": v["rows"],
                    "img_base64": base64.b64encode(v["img_bytes"]).decode("utf-8") if v["img_bytes"] else None,
                }
            )
    return resp


class BuildRequest(BaseModel):
    selected_visual_ids: List[str]
    custom_mindmap_images: List[str] = []


@app.post("/api/build-pdf/{job_id}")
def build_pdf_endpoint(job_id: str, req: BuildRequest):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    try:
        job = JOBS[job_id]
        pdf_bytes = build_final_pdf_bytes(
            job,
            req.selected_visual_ids,
            req.custom_mindmap_images,
        )
        out_name = make_dot_pdf_name(job["pdf_name"]).replace('"', "")
        ascii_name = out_name.encode("ascii", "ignore").decode("ascii").strip() or "notes(.).pdf"
        utf8_name = quote(out_name)
        return StreamingResponse(
            io.BytesIO(pdf_bytes),
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{ascii_name}"; filename*=UTF-8\'\'{utf8_name}',
                "X-Output-Filename": ascii_name,
            },
        )
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")