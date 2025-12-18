#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
combined_product_nutrition_vetted_links.py
------------------------------------------
Combined script: find + vet BOTH product photo and nutrition label image LINKS.

Key features:
- Bing Images discovery only (no product-page scraping)
- Logs candidate image_url + page_url + page_title
- Gemini SDK vets candidates using in-memory image downloads (no files written)
- One manifest row per item
- Configurable:
    K = candidates kept + logged
    V = candidates vetted (downloaded + sent to Gemini)
- Always selects a best link (fallback if Gemini doesn't accept)
- Flags whether selected product+nutrition share the same page url
- Python 3.9.6 compatible (no union-type syntax)

Install:
  pip install requests pillow google-generativeai

Env:
  macOS/Linux:   export GEMINI_API_KEY="YOUR_KEY"
  PowerShell:    $env:GEMINI_API_KEY="YOUR_KEY"

Run:
  python3 combined_product_nutrition_vetted_links.py \
    --csv "Pratts_webscraping.csv" \
    --manifest "combined_manifest.csv" \
    --use-gemini --gemini-model gemini-2.5-flash --log-gemini \
    --limit 10
"""

import os
import re
import csv
import sys
import time
import json
import html
import difflib
import argparse
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from urllib.parse import quote_plus, urlparse, parse_qsl, urlencode, urlunparse

import requests
from PIL import Image
from io import BytesIO

import google.generativeai as genai


HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; PepperImageScraper/1.0)",
    "Accept-Language": "en-US,en;q=0.9",
}

BLOCKED_DOMAINS = {
    "wallpaperaccess.com", "wallpapercave.com", "wallpaperflare.com",
    "wallpapers.com", "hdwallpaper.com", "unsplash.com",
    "pinterest.com", "reddit.com",
    "facebook.com", "instagram.com", "twitter.com", "x.com",
    "gettyimages.com", "alamy.com", "shutterstock.com", "istockphoto.com",
    "dreamstime.com", "123rf.com", "freepik.com", "depositphotos.com", "pexels.com",
}

TRUSTED_RETAILERS = [
    "amazon.com", "walmart.com", "target.com", "costco.com", "samsclub.com",
    "instacart.com", "kroger.com", "wholefoodsmarket.com", "aldi.us", "lidl.com",
    "freshdirect.com", "boxed.com", "heb.com", "publix.com", "albertsons.com",
]

SECOND_LEVEL_TLDS = {
    "co.uk", "com.au", "com.br", "com.mx", "com.sg", "com.tr", "co.nz", "co.jp", "co.in"
}

STOP_BRANDS = {"n/a", "na", "none", "unknown", "misc", "various", "generic", "-"}

DEFAULT_K = 5
DEFAULT_V = 5

# Gemini OCR via REST (Generative Language API)
GEMINI_REST_BASE = "https://generativelanguage.googleapis.com/v1beta"


# --- Small utilities ---

def log(msg):
    print(msg, flush=True)

def dbg(msg):
    print(msg, file=sys.stderr, flush=True)

def normalize_brand(b):
    return re.sub(r"[^a-z0-9]+", "", (b or "").lower())

def is_valid_brand(brand):
    if not brand:
        return False
    b = brand.strip().lower()
    if not b or b in STOP_BRANDS:
        return False
    return len(normalize_brand(b)) >= 2

def base_domain_from_host(host):
    host = (host or "").lower().strip()
    parts = host.split(".")
    if len(parts) < 2:
        return host
    last2 = ".".join(parts[-2:])
    if last2 in SECOND_LEVEL_TLDS and len(parts) >= 3:
        return ".".join(parts[-3:])
    return last2

def base_domain_from_url(u):
    try:
        host = urlparse(u).netloc
        if host.startswith("www."):
            host = host[4:]
        return base_domain_from_host(host)
    except Exception:
        return ""

def safe_strip(s):
    return (s or "").strip()

def tokenize_lower(s):
    return [t for t in re.split(r"[^a-z0-9]+", (s or "").lower()) if len(t) >= 3]

def strip_tracking(url):
    """
    Normalize URL for comparison/auditing:
    - remove fragment
    - remove common tracking params (utm_*, gclid, fbclid, msclkid, etc.)
    """
    if not url:
        return ""
    try:
        u = urlparse(url)
        q = parse_qsl(u.query, keep_blank_values=True)
        filtered = []
        for k, v in q:
            kl = (k or "").lower()
            if kl.startswith("utm_"):
                continue
            if kl in ("gclid", "fbclid", "msclkid", "yclid", "igshid"):
                continue
            filtered.append((k, v))
        new_query = urlencode(filtered, doseq=True)
        u2 = u._replace(query=new_query, fragment="")
        return urlunparse(u2)
    except Exception:
        return url

# --- Pack size extraction (optional) ---

_UNIT_NORMALIZATION = {
    "LB": "LB", "LBS": "LB", "POUND": "LB", "POUNDS": "LB",
    "OZ": "OZ", "OUNCE": "OZ", "OUNCES": "OZ",
    "GL": "GL", "GAL": "GAL", "GALLON": "GAL", "GALLONS": "GAL",
    "CT": "CT", "COUNT": "CT",
}

def extract_pack_size(text):
    if not text:
        return ""
    up = text.upper()

    m1 = re.search(
        r"\b(\d+)\s*/\s*(\d+\.?\d*)\s*(LB|LBS?|POUND|POUNDS|OZ|OUNCE|OUNCES|GL|GAL|GALLON|GALLONS|CT|COUNT)\b",
        up
    )
    if m1:
        qty1, qty2, unit = m1.groups()
        unit_norm = _UNIT_NORMALIZATION.get(unit, unit)
        return "%s/%s %s" % (qty1, qty2, unit_norm)

    m2 = re.search(
        r"\b(\d+\.?\d*)\s*(LB|LBS?|POUND|POUNDS|OZ|OUNCE|OUNCES|GL|GAL|GALLON|GALLONS|CT|COUNT)\b",
        up
    )
    if m2:
        qty, unit = m2.groups()
        unit_norm = _UNIT_NORMALIZATION.get(unit, unit)
        return "%s %s" % (qty, unit_norm)

    return ""



# --- Title enrichment + fuzzy matching (for deterministic scoring) ---

_STOPWORDS = set([
    "the","and","with","for","a","an","of","to","in","on","at","by",
    "pack","case","count","ct","oz","ounce","ounces","ml","l","g","kg",
    "lb","lbs","pound","pounds","serving","servings","nutrition","facts","label"
])

def normalize_for_match(s: str) -> str:
    s = safe_strip(s).lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def token_sort_string(s: str) -> str:
    toks = [t for t in normalize_for_match(s).split() if t and t not in _STOPWORDS]
    toks.sort()
    return " ".join(toks)

def fuzzy_ratio(a: str, b: str) -> int:
    """Lightweight fuzzy ratio 0..100 without external deps."""
    a0 = normalize_for_match(a)
    b0 = normalize_for_match(b)
    if not a0 or not b0:
        return 0

    if a0 in b0 or b0 in a0:
        return 100

    # Base ratios
    r1 = difflib.SequenceMatcher(None, a0, b0).ratio()
    r2 = difflib.SequenceMatcher(None, token_sort_string(a0), token_sort_string(b0)).ratio()

    # Token overlap ratio
    ta = set(token_sort_string(a0).split())
    tb = set(token_sort_string(b0).split())
    j = (len(ta & tb) / max(1, len(ta | tb)))

    return int(round(100 * max(r1, r2, j)))

def fetch_page_title(page_url: str, timeout_s: int = 8) -> str:
    """Fetch HTML title/og:title from a host page URL. Best-effort; returns '' on failure."""
    if not page_url or not page_url.startswith("http"):
        return ""
    try:
        r = http_get(page_url, timeout=timeout_s)
        html_text = r.text or ""
        # og:title first
        m = re.search(r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)["\']', html_text, re.I)
        if m:
            return html.unescape(m.group(1)).strip()[:300]
        # <title>
        m = re.search(r"<title[^>]*>(.*?)</title>", html_text, re.I | re.S)
        if m:
            t = re.sub(r"\s+", " ", m.group(1))
            return html.unescape(t).strip()[:300]
        return ""
    except Exception:
        return ""

def enrich_page_titles(cands, timeout_s: int = 8, max_pages: int = 8):
    """Populate candidate.page_title_fetched for the first max_pages candidates that have a page_url."""
    n = 0
    for c in cands:
        if n >= max_pages:
            break
        if not c.page_url:
            continue
        if getattr(c, "page_title_fetched", ""):
            continue
        t = fetch_page_title(c.page_url, timeout_s=timeout_s)
        if t:
            c.page_title_fetched = t
        n += 1

# --- Bing Images parsing ---

@dataclass
class Candidate:
    image_url: str
    page_url: str
    page_title: str
    page_title_fetched: str = ""
    score: int = 0

def http_get(url, timeout=15):
    r = requests.get(url, headers=HEADERS, timeout=timeout, allow_redirects=True)
    r.raise_for_status()
    return r

def bing_image_search_candidates(query, max_results, pause_s):
    """
    Returns list of Candidate(image_url, page_url, page_title).
    We parse Bing Images HTML "m" JSON blobs which often include:
      murl (image URL), purl (page URL), t (title)
    """
    q = quote_plus(query)
    url = "https://www.bing.com/images/search?q=%s&form=HDRSC3&first=1" % q
    try:
        r = http_get(url, timeout=15)
        html_text = r.text
    except Exception as e:
        dbg("[bing] query failed: %s | %s" % (query, e))
        return []

    out = []
    # Primary parse: m="({...})"
    for m in re.finditer(r'm="({[^"]+})"', html_text):
        try:
            blob = html.unescape(m.group(1))
            j = json.loads(blob)
            image_url = j.get("murl") or ""
            page_url = j.get("purl") or ""
            title = j.get("t") or j.get("pt") or ""
            if image_url.startswith("http"):
                out.append(Candidate(image_url=image_url, page_url=page_url, page_title=title))
                if len(out) >= max_results:
                    break
        except Exception:
            continue

    # Fallback: if nothing, try a looser regex for murl (page/title may be missing)
    if not out:
        for m in re.finditer(r'"murl":"(http[^"]+)"', html_text):
            image_url = m.group(1)
            out.append(Candidate(image_url=image_url, page_url="", page_title=""))
            if len(out) >= max_results:
                break

    time.sleep(pause_s)
    return out

def filter_and_dedupe(cands):
    seen = set()
    out = []
    for c in cands:
        if not c.image_url:
            continue
        bd = base_domain_from_url(c.image_url)
        if bd and bd in BLOCKED_DOMAINS:
            continue
        key = c.image_url
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


# --- Scoring/ranking ---

def score_candidate(candidate, brand_domain, item_text, mode):
    """
    mode: "product" or "nutrition"
    Lower score = better.
    """
    u = candidate.image_url or ""
    bd = base_domain_from_url(u)
    score = 100

    # Prefer fetched page title when available (more reliable than Bing tile text)
    page_title = (getattr(candidate, "page_title_fetched", "") or candidate.page_title or "").strip()
    page_url = (candidate.page_url or "").lower()

    # Domain preference
    if brand_domain and bd == brand_domain:
        score -= 35
    elif bd in TRUSTED_RETAILERS:
        score -= 20
    else:
        score -= 5

    path = urlparse(u).path.lower()

    # Penalize obvious junk
    if any(w in path for w in ("logo", "icon", "vector", "brandmark", "logotype")):
        score += 30
    if any(w in path for w in ("wallpaper", "background", "pattern", "texture")):
        score += 40
    if any(w in path for w in ("portrait", "headshot", "celebrity", "red-carpet")):
        score += 60

    # Token overlap (mild boost)
    overlap = 0
    for t in tokenize_lower(item_text):
        if t in path:
            overlap += 1
        if t and page_url and t in page_url:
            overlap += 1
    score -= 6 * overlap

    # Nutrition nudges from URL/path
    if mode == "nutrition":
        if any(k in path for k in ("nutrition", "facts", "label", "nfp", "nf")):
            score -= 18
        # Penalize front-of-pack marketing-y
        if any(k in path for k in ("front", "hero", "lifestyle", "serving-suggestion")):
            score += 10

        # Deterministic fuzzy match on host page title + URL to reduce reliance on AI vetting
        brand = brand_domain or ""
        title_for_match = page_title or ""

        brand_score = max(fuzzy_ratio(brand, title_for_match), fuzzy_ratio(brand, page_url))
        item_score = max(fuzzy_ratio(item_text, title_for_match), fuzzy_ratio(item_text, page_url))

        # Penalize low relevance; reward strong co-occurrence
        if brand_score >= 80:
            score -= 10
        elif brand_score >= 60:
            score -= 5
        else:
            score += 8

        if item_score >= 80:
            score -= 12
        elif item_score >= 60:
            score -= 6
        else:
            score += 10

        if brand_score >= 70 and item_score >= 70:
            score -= 10

        # Store components for auditing/debug (safe even if not used)
        candidate._brand_fuzzy = brand_score
        candidate._item_fuzzy = item_score
        candidate._title_used = "fetched" if getattr(candidate, "page_title_fetched", "") else ("bing" if candidate.page_title else "")

    # Product-specific nudges
    if mode == "product":
        if any(k in path for k in ("pack", "package", "product", "sku", "front")):
            score -= 8

    return score


def clamp(v, lo=0, hi=100):
    try:
        v = float(v)
    except Exception:
        return lo
    return max(lo, min(hi, v))

def score_to_confidence(score, mode):
    # Lower score is better. Map typical score ranges (~40..140) into 0..100.
    # Tuned for deterministic filtering; adjust constants if needed.
    base = 140.0 - float(score if score is not None else 140.0)
    if mode == "product":
        base = 135.0 - float(score if score is not None else 135.0)
    return clamp(base, 0, 100)

def apply_vetting_to_confidence(conf, vet_result: 'VetResult'):
    if vet_result is None or not getattr(vet_result, "used", False):
        return int(round(clamp(conf)))
    verdict = (vet_result.verdict or "").strip().lower()
    vconf = clamp((vet_result.confidence or 0.0) * 100.0)
    if verdict == "accept":
        return int(round(clamp(0.75 * conf + 0.25 * vconf)))
    if verdict == "reject":
        return int(round(min(conf, 25)))
    # uncertain
    return int(round(clamp(conf * 0.85)))

def nutrition_confidence_from_candidate(nutr_sel, nutr_sel_vr, nutr_ocr_conf, nutr_ocr_err):
    if nutr_sel is None:
        return 0
    conf = score_to_confidence(getattr(nutr_sel, "score", None), mode="nutrition")
    brand_f = getattr(nutr_sel, "_brand_fuzzy", 0)
    item_f = getattr(nutr_sel, "_item_fuzzy", 0)

    # Positive agreement bonuses
    if item_f >= 80 and brand_f >= 60:
        conf = clamp(conf + 10)
    elif item_f >= 70 and brand_f >= 50:
        conf = clamp(conf + 6)

    # Explicit mismatch penalty (strong item signal, weak brand signal)
    if item_f >= 80 and brand_f < 35:
        conf = clamp(conf - 15)

    conf = apply_vetting_to_confidence(conf, nutr_sel_vr)

    # OCR signal (only affects if OCR attempted)
    if nutr_ocr_conf == "high":
        conf = clamp(conf + 5)
    elif nutr_ocr_conf == "low":
        conf = clamp(conf - 5)
    if nutr_ocr_err:
        conf = clamp(conf - 8)

    return int(round(conf))

def product_confidence_from_candidate(prod_sel, prod_sel_vr):
    if prod_sel is None:
        return 0
    conf = score_to_confidence(getattr(prod_sel, "score", None), mode="product")
    conf = apply_vetting_to_confidence(conf, prod_sel_vr)
    return int(round(conf))


# --- Gemini vetting (in-memory downloads) ---

@dataclass
class VetResult:
    verdict: str       # accept|reject|uncertain
    confidence: float  # 0..1
    reason: str
    used: bool
    fetch_ok: bool

def init_gemini_or_none(model_name):
    api_key = safe_strip(os.environ.get("GEMINI_API_KEY"))
    if not api_key:
        return None, "GEMINI_API_KEY not set"
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(model_name)
        # connectivity check
        resp = model.generate_content("Reply with exactly: OK")
        txt = safe_strip(getattr(resp, "text", ""))
        return model, "connectivity_ok:%s" % (txt or "no_text")
    except Exception as e:
        return None, "gemini_init_failed:%s" % e

def fetch_image_bytes(url, timeout_s, max_bytes):
    """
    Fetch image bytes with size guard.
    Returns (ok, bytes_or_none, reason).
    """
    try:
        with requests.get(url, headers=HEADERS, timeout=timeout_s, stream=True, allow_redirects=True) as r:
            r.raise_for_status()
            ctype = (r.headers.get("Content-Type") or "").lower()
            if "image" not in ctype:
                # sometimes missing, but usually present; treat as failure to avoid garbage
                return False, None, "not_image_content_type:%s" % (ctype or "missing")

            buf = BytesIO()
            total = 0
            for chunk in r.iter_content(chunk_size=64 * 1024):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    return False, None, "image_too_large>%d_bytes" % max_bytes
                buf.write(chunk)
            return True, buf.getvalue(), "ok"
    except Exception as e:
        return False, None, "fetch_failed:%s" % e

def build_prompt(mode, brand, item, pack):
    if mode == "product":
        return (
            "Return ONLY valid JSON with exactly these keys:\n"
            '  verdict: one of ["accept","reject","uncertain"]\n'
            "  confidence: a number from 0.0 to 1.0\n"
            "  reason: a short string\n\n"
            "ACCEPT only if the image clearly shows the PRODUCT/PACKAGING for this item.\n"
            "REJECT if the image is primarily: person/people, face, celebrity, tree/forest/nature, building,\n"
            "logo/icon, banner/graphic, wallpaper, unrelated object.\n"
            'If unsure, use "uncertain". Be conservative.\n\n'
            "Item context:\n"
            "- brand: %s\n"
            "- item: %s\n"
            "- pack: %s\n"
        ) % (brand, item, pack if pack else "(none)")

    # nutrition
    return (
        "Return ONLY valid JSON with exactly these keys:\n"
        '  verdict: one of ["accept","reject","uncertain"]\n'
        "  confidence: a number from 0.0 to 1.0\n"
        "  reason: a short string\n\n"
        "ACCEPT only if the image clearly shows a NUTRITION FACTS panel / nutrition table for this item.\n"
        "REJECT if it is front-of-pack marketing, ingredients-only (no nutrition table), lifestyle photo,\n"
        "person/people, tree/nature, logo/icon, banner/graphic, wallpaper, or unrelated.\n"
        'If unsure, use "uncertain". Be conservative.\n\n'
        "Item context:\n"
        "- brand: %s\n"
        "- item: %s\n"
        "- pack: %s\n"
    ) % (brand, item, pack if pack else "(none)")

def gemini_vet_candidate(model, mode, brand, item, pack, image_url, timeout_s, max_bytes):
    if model is None:
        return VetResult(verdict="uncertain", confidence=0.0, reason="gemini_disabled", used=False, fetch_ok=False)

    ok, data, fetch_reason = fetch_image_bytes(image_url, timeout_s=timeout_s, max_bytes=max_bytes)
    if not ok or not data:
        return VetResult(verdict="uncertain", confidence=0.0, reason=fetch_reason, used=True, fetch_ok=False)

    try:
        img = Image.open(BytesIO(data))
        prompt = build_prompt(mode, brand, item, pack)
        resp = model.generate_content([prompt, img])
        text = safe_strip(getattr(resp, "text", ""))

        # Strip code fences if present
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

        j = json.loads(text)
        verdict = safe_strip(str(j.get("verdict", "uncertain")).lower())
        confidence = float(j.get("confidence", 0.0))
        reason = safe_strip(str(j.get("reason", ""))) or "no_reason"

        if verdict not in ("accept", "reject", "uncertain"):
            verdict = "uncertain"
        if confidence < 0.0:
            confidence = 0.0
        if confidence > 1.0:
            confidence = 1.0

        return VetResult(verdict=verdict, confidence=confidence, reason=reason, used=True, fetch_ok=True)
    except Exception as e:
        return VetResult(verdict="uncertain", confidence=0.0, reason="gemini_error:%s" % e, used=True, fetch_ok=True)


# --- Gemini OCR (nutrition label image -> text) ---

def _b64(b):
    import base64
    return base64.b64encode(b).decode("ascii")

def _safe_json_extract(s):
    s = (s or "").strip()
    if not s:
        return None
    if s.startswith("{") and s.endswith("}"):
        try:
            return json.loads(s)
        except Exception:
            pass
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None

def gemini_ocr_image(image_bytes, api_key, model_name, timeout_s=60):
    """
    Mirrors nutritional.py OCR prompt + strict JSON parsing:
    returns (nutrition_text, ingredients_text).
    """
    if not api_key:
        return "", ""

    prompt = (
        "You are extracting food label information from an image.\n"
        "Task:\n"
        "1) Extract Ingredients (if present).\n"
        "2) Extract Nutrition Facts values (calories, fat, carbs, protein, sodium, sugar, serving size) if present.\n"
        "Output STRICT JSON with keys: ingredients_text, nutrition_text.\n"
        "If a field is not present, return an empty string for that key.\n"
    )

    endpoint = "%s/models/%s:generateContent?key=%s" % (GEMINI_REST_BASE, model_name, api_key)
    payload = {
        "contents": [{
            "role": "user",
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": _b64(image_bytes)}},
            ],
        }],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 1024},
    }

    try:
        rr = requests.post(
            endpoint,
            headers={"Content-Type": "application/json"},
            data=json.dumps(payload),
            timeout=timeout_s,
        )
        rr.raise_for_status()
        data = rr.json()
        text = ""
        cands = data.get("candidates", [])
        if cands:
            parts = cands[0].get("content", {}).get("parts", [])
            text = "\n".join(p.get("text", "") for p in parts if isinstance(p, dict))
        text = safe_strip(text)

        parsed = _safe_json_extract(text)
        if not isinstance(parsed, dict):
            return "", ""

        ing = safe_strip(parsed.get("ingredients_text") or "")
        nut = safe_strip(parsed.get("nutrition_text") or "")
        return nut, ing
    except Exception as e:
        dbg("[gemini_ocr] failed: %s: %s" % (type(e).__name__, e))
        return "", ""

def download_image_bytes(url, timeout_s=25, max_bytes=8_000_000):
    """Streaming download with size guard; mirrors nutritional.py behavior."""
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout_s, stream=True, allow_redirects=True)
        r.raise_for_status()
        ctype = (r.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        buf = bytearray()
        for chunk in r.iter_content(chunk_size=65536):
            if not chunk:
                continue
            buf.extend(chunk)
            if len(buf) > max_bytes:
                return None, "too_large"
        data = bytes(buf)

        if ctype.startswith("image/"):
            return data, ""

        # fallback: trust file extension + magic bytes
        if re.search(r"\.(jpg|jpeg|png|webp)(\?|$)", url, flags=re.IGNORECASE):
            if data.startswith(b"\xff\xd8\xff") or data.startswith(b"\x89PNG") or data[:4] == b"RIFF":
                return data, ""

        return None, "not_image_content_type:%s" % (ctype or "unknown")
    except Exception as e:
        return None, "%s:%s" % (type(e).__name__, e)

def label_text_looks_valid(text):
    t = (text or "").lower()
    if "nutrition" not in t or "calories" not in t:
        return False
    hits = sum(1 for k in ["serving", "fat", "sodium", "carbohydrate", "protein", "ingredients"] if k in t)
    return hits >= 2 and len(t) >= 120

# --- OCR URL upgrade + robust extraction ---

MIN_OCR_SHORT_SIDE_PX = 450  # used only for confidence labeling (OCR still runs regardless)

def build_ocr_url_candidates(url):
    """Return URLs to try for OCR, preferring higher-quality variants when detectable (e.g., Cloudinary)."""
    u = safe_strip(url)
    if not u:
        return []
    cands = []
    # Cloudinary: q_auto:low often crushes small text; try higher quality first.
    if "/image/upload/" in u and "q_auto:low" in u:
        cands.append(u.replace("q_auto:low", "q_auto:best"))
        cands.append(u.replace("q_auto:low", "q_auto"))
    cands.append(u)

    # de-dup while preserving order
    out = []
    seen = set()
    for x in cands:
        if x and x not in seen:
            out.append(x)
            seen.add(x)
    return out

def image_dims_from_bytes(image_bytes):
    try:
        im = Image.open(BytesIO(image_bytes))
        return int(im.size[0]), int(im.size[1])
    except Exception:
        return None, None

def gemini_ocr_image_plaintext(image_bytes, api_key, model_name, timeout_s=60):
    """Fallback OCR: ask Gemini for plain text (no JSON)."""
    prompt = (
        "Extract all readable text from this product label image. "
        "Return ONLY the raw text you can read, with line breaks preserved when possible. "
        "Do not add commentary or interpretation."
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/png", "data": _b64(image_bytes)}},
                ]
            }
        ],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 2048},
    }
    url = f"{GEMINI_REST_BASE}/models/{model_name}:generateContent?key={api_key}"
    try:
        r = requests.post(url, json=payload, timeout=timeout_s)
        if r.status_code != 200:
            return ""
        data = r.json()
        parts = (((data.get("candidates") or [{}])[0]).get("content") or {}).get("parts") or []
        txt = "".join([p.get("text", "") for p in parts]).strip()
        return txt
    except Exception:
        return ""

def split_ingredients_from_plaintext(txt):
    """Best-effort split of Ingredients from a plaintext OCR block."""
    if not txt:
        return "", ""
    t = txt.strip()
    m = re.search(r'(?i)\bingredients\b\s*[:\-]?', t)
    if not m:
        return t, ""
    ing = t[m.start():].strip()
    nut = t[:m.start()].strip()
    return nut, ing

def confidence_from_ocr_text(nutrition_text, ingredients_text, dims):
    """Return (conf_label, conf_notes). OCR always runs; dims only influence the label."""
    text = (nutrition_text or "") + "\n" + (ingredients_text or "")
    text = text.strip()
    if not text:
        return "", "empty_text"
    conf = "high" if label_text_looks_valid(nutrition_text or text) else "low"
    w, h = dims if dims else (None, None)
    if w and h and min(w, h) < MIN_OCR_SHORT_SIDE_PX:
        # Do not block OCR; just downgrade to low because small labels are less reliable.
        conf = "low"
        return conf, "low_res:%sx%s" % (w, h)
    return conf, ""

def run_nutrition_ocr(nutr_image_url, api_key, model_name, image_timeout_s, ocr_timeout_s, max_ocr_bytes):
    """
    Always downloads the image first, then runs OCR on bytes.
    Tries upgraded URL variants (e.g., Cloudinary) and a plaintext fallback if JSON OCR returns empty.
    Returns: (nutrition_text, ingredients_text, conf_label, err, ocr_source_url, attempts, dims_str, conf_notes)
    """
    if not nutr_image_url:
        return "", "", "", "no_image_url", "", "0", "", ""

    attempts = 0
    last_err = ""
    for try_url in build_ocr_url_candidates(nutr_image_url):
        bts, err = download_image_bytes(try_url, timeout_s=image_timeout_s, max_bytes=max_ocr_bytes)
        if not bts:
            last_err = "download_failed:%s" % err
            continue

        w, h = image_dims_from_bytes(bts)
        dims_str = ("%sx%s" % (w, h)) if (w and h) else ""

        # Attempt 1: strict JSON contract
        attempts += 1
        nutr_txt, ing_txt = gemini_ocr_image(
            image_bytes=bts,
            api_key=api_key,
            model_name=model_name,
            timeout_s=int(ocr_timeout_s),
        )
        if nutr_txt or ing_txt:
            conf, notes = confidence_from_ocr_text(nutr_txt, ing_txt, (w, h))
            return nutr_txt, ing_txt, conf, "", try_url, str(attempts), dims_str, notes

        # Attempt 2: plaintext fallback (handles non-JSON responses)
        attempts += 1
        plain = gemini_ocr_image_plaintext(
            image_bytes=bts,
            api_key=api_key,
            model_name=model_name,
            timeout_s=int(ocr_timeout_s),
        )
        if plain:
            nutr2, ing2 = split_ingredients_from_plaintext(plain)
            conf, notes = confidence_from_ocr_text(nutr2, ing2, (w, h))
            return nutr2, ing2, conf, "", try_url, str(attempts), dims_str, notes

        last_err = "ocr_empty"

    if not last_err:
        last_err = "ocr_empty"
    return "", "", "", last_err, "", str(attempts), "", ""

# --- CSV column detection ---

def find_col_index(header, names):
    """
    Case-insensitive. Returns index or None.
    """
    lower = [h.strip().lower() for h in header]
    for n in names:
        nn = n.lower()
        if nn in lower:
            return lower.index(nn)
    return None

def detect_item_id_column(header):
    """
    Priority order for item ID-like columns.
    """
    candidates = ["item_id", "itemid", "product_id", "sku", "external_id", "id"]
    return find_col_index(header, candidates)

def detect_brand_item_columns(header):
    brand_idx = find_col_index(header, ["brand", "brands"])
    item_idx = find_col_index(header, ["item", "name", "product", "item name", "product name"])
    if brand_idx is None or item_idx is None:
        raise SystemExit("Could not detect Brand/Item columns. Please name them 'Brand' and 'Item'.")
    return brand_idx, item_idx

def detect_description_column(header):
    return find_col_index(header, ["description", "desc", "item description", "product description"])


# --- Pipeline core ---

def build_queries(mode, brand, item, pack):
    base = " ".join([s for s in [brand, item, pack] if safe_strip(s)])
    if mode == "product":
        primary = (base + " product packaging photo").strip()
        fallback = (base + " product photo").strip()
        return primary, fallback
    # nutrition
    primary = (base + " nutrition facts label").strip()
    fallback = (base + " nutrition label").strip()
    return primary, fallback

def pick_brand_domain_heuristic(brand):
    """
    Lightweight heuristic; not guaranteed. Used only for ranking boosts.
    We do NOT web search. If it can't be inferred, return "".
    """
    if not is_valid_brand(brand):
        return ""
    key = normalize_brand(brand)
    if not key:
        return ""
    # This is intentionally conservative; we don't guess .com reliably.
    # We'll just use brand keyword matching in scoring, not strict domain checks.
    return ""

def rerank_candidates(cands, brand_domain, item_text, mode):
    # For nutrition labels, host-page HTML titles are often a strong signal for
    # brand+item relevance and greatly improve deterministic scoring.
    if mode == "nutrition":
        enrich_page_titles(cands, timeout_s=8, max_pages=8)

    for c in cands:
        c.score = score_candidate(c, brand_domain, item_text, mode)
    cands.sort(key=lambda x: x.score)
    return cands


def select_with_vetting(model, mode, brand, item, pack,
                        cands, k, v,
                        accept_threshold, reject_threshold,
                        log_gemini,
                        image_timeout_s, max_image_bytes):
    """
    Returns:
      selected_candidate (Candidate or None),
      selected_status: ok|fallback|no_result
      selected_index (1-based) or 0
      selected_vet (VetResult)
      per_candidate_vet: List[VetResult] length k (blank/default for non-vetted)
      per_candidate_fetch: track if download succeeded in-memory
      query_used string set by caller
    """
    # Ensure at most K
    cands_k = cands[:k]
    # Fill to k with empty placeholders for stable manifest columns
    while len(cands_k) < k:
        cands_k.append(Candidate(image_url="", page_url="", page_title="", score=999999))

    # Clamp V
    if v > k:
        v = k
    if v < 0:
        v = 0

    vet_results = []
    selected = None
    selected_vr = VetResult(verdict="", confidence=0.0, reason="", used=False, fetch_ok=False)
    selected_index = 0

    # Fallback: best-ranked candidate that exists (even if fetch/vet fails)
    fallback = None
    for c in cands_k:
        if c.image_url:
            fallback = c
            break

    # Vet first V candidates
    for i in range(k):
        c = cands_k[i]
        if i < v and c.image_url:
            vr = gemini_vet_candidate(
                model=model,
                mode=mode,
                brand=brand,
                item=item,
                pack=pack,
                image_url=c.image_url,
                timeout_s=image_timeout_s,
                max_bytes=max_image_bytes
            )
            vet_results.append(vr)

            if log_gemini and vr.used:
                log("  - %s cand#%d: verdict=%s conf=%.2f reason=%s" %
                    (mode.upper(), i + 1, vr.verdict, vr.confidence, vr.reason))

            if vr.verdict == "accept" and vr.confidence >= accept_threshold:
                selected = c
                selected_vr = vr
                selected_index = i + 1
                break
        else:
            vet_results.append(VetResult(verdict="", confidence=0.0, reason="", used=False, fetch_ok=False))

    # If selected, status ok
    if selected is not None:
        return cands_k, vet_results, selected, "ok", selected_index, selected_vr

    # Else choose fallback if exists
    if fallback is not None:
        # try to find its index
        idx = 0
        for i, c in enumerate(cands_k):
            if c.image_url == fallback.image_url:
                idx = i + 1
                break
        # If fallback was vetted, keep its vet result; else blank
        fb_vr = VetResult(verdict="", confidence=0.0, reason="fallback_no_accept", used=False, fetch_ok=False)
        if idx > 0 and idx <= len(vet_results):
            # only if it was within vetted range and had a used result
            vr = vet_results[idx - 1]
            if vr.used:
                fb_vr = vr
            else:
                fb_vr.reason = "fallback_no_accept"
        return cands_k, vet_results, fallback, "fallback", idx, fb_vr

    # No candidates at all
    return cands_k, vet_results, None, "no_result", 0, VetResult(verdict="", confidence=0.0, reason="no_candidates", used=False, fetch_ok=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--manifest", default="combined_manifest.csv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sleep", type=float, default=1.5)

    ap.add_argument("--candidates-found", type=int, default=DEFAULT_K)   # K
    ap.add_argument("--candidates-vetted", type=int, default=DEFAULT_V)  # V
    ap.add_argument("--max-results", type=int, default=12)               # Bing fetch depth

    ap.add_argument("--use-gemini", action="store_true")
    ap.add_argument("--gemini-model", default="gemini-2.5-flash")
    ap.add_argument("--gemini-accept-threshold", type=float, default=0.65)
    ap.add_argument("--gemini-reject-threshold", type=float, default=0.55)  # reserved (not used as hard gate)
    ap.add_argument("--log-gemini", action="store_true")

    # Optional: OCR selected nutrition label image (uses nutritional.py logic)
    ap.add_argument("--ocr-nutrition", action="store_true", help="Run Gemini OCR on selected nutrition_image_url")
    ap.add_argument("--ocr-timeout", type=int, default=60, help="Gemini OCR timeout (seconds)")
    ap.add_argument("--ocr-max-image-mb", type=float, default=8.0, help="Max image size to download for OCR")

    ap.add_argument("--image-timeout", type=float, default=12.0)
    ap.add_argument("--max-image-mb", type=float, default=4.0)

    args = ap.parse_args()

    K = int(args.candidates_found)
    V = int(args.candidates_vetted)
    if K <= 0:
        K = DEFAULT_K
    if V < 0:
        V = 0
    if V > K:
        V = K

    max_image_bytes = int(args.max_image_mb * 1024 * 1024)

    # Gemini init
    model = None
    gemini_status = "disabled"
    if args.use_gemini:
        model, gemini_status = init_gemini_or_none(args.gemini_model)

    log("=== Startup ===")
    log("CSV: %s" % args.csv)
    log("Manifest: %s" % args.manifest)
    log("K candidates-found: %d | V candidates-vetted: %d" % (K, V))
    log("Gemini requested: %s" % ("yes" if args.use_gemini else "no"))
    log("Gemini model: %s" % args.gemini_model)
    log("Gemini status: %s" % gemini_status)
    log("Max image bytes (for vetting): %d" % max_image_bytes)
    log("===============")

    # Read CSV
    with open(args.csv, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    if not rows:
        raise SystemExit("CSV is empty")

    header = rows[0]
    data_rows = rows[1:]
    if args.limit and args.limit > 0:
        data_rows = data_rows[:args.limit]

    brand_idx, item_idx = detect_brand_item_columns(header)
    desc_idx = detect_description_column(header)
    id_idx = detect_item_id_column(header)

    # Build manifest columns (final selections only; no per-candidate outputs)
    prod_cand_cols = []
    nutr_cand_cols = []

    out_header = [
        "item_id",
        "brand",
        "item",
        "pack_size",

        "product_image_url",
        "product_page_url",
        "product_page_title",
        "product_final_confidence",
        "product_gemini_verdict",
        "product_gemini_confidence",
        "product_gemini_reason",

        "nutrition_image_url",
        "nutrition_page_url",
        "nutrition_page_title",
        "nutrition_title_source",
        "nutrition_final_confidence",
        "nutrition_gemini_verdict",
        "nutrition_gemini_confidence",
        "nutrition_gemini_reason",
        "nutrition_ai_trigger_reason",

        "combined_final_confidence",

        # OCR outputs (if enabled)
        "nutrition_ocr_confidence",
        "nutrition_ocr_source_url",
        "nutrition_ocr_attempts",
        "nutrition_ocr_image_dims",
        "nutrition_ocr_confidence_notes",
        "nutrition_ocr_nutrition_text",
        "nutrition_ocr_ingredients_text",
        "nutrition_ocr_error",
    ]

    with open(args.manifest, "w", newline="", encoding="utf-8") as mf:
        mw = csv.writer(mf)
        mw.writerow(out_header)
        mf.flush()

        for row_i, r in enumerate(data_rows, start=1):
            # --- per-row defaults (avoid NameError on any early/empty selection paths) ---
            product_final_conf = 0
            nutrition_final_conf = 0
            combined_final_conf = 0
            same_page = False

            brand = safe_strip(r[brand_idx] if brand_idx < len(r) else "")
            item = safe_strip(r[item_idx] if item_idx < len(r) else "")
            item_id = safe_strip(r[id_idx] if (id_idx is not None and id_idx < len(r)) else "")

            desc = ""
            if desc_idx is not None and desc_idx < len(r):
                desc = safe_strip(r[desc_idx])

            pack = extract_pack_size(item) or extract_pack_size(desc) or ""

            # Queries
            prod_q1, prod_q2 = build_queries("product", brand, item, pack)
            nutr_q1, nutr_q2 = build_queries("nutrition", brand, item, pack)

            brand_domain = pick_brand_domain_heuristic(brand)  # currently ""

            # --- Product candidates from Bing
            prod_cands = bing_image_search_candidates(prod_q1, max_results=args.max_results, pause_s=args.sleep)
            prod_cands = filter_and_dedupe(prod_cands)
            prod_query_used = prod_q1

            if not prod_cands:
                prod_cands = bing_image_search_candidates(prod_q2, max_results=args.max_results, pause_s=args.sleep)
                prod_cands = filter_and_dedupe(prod_cands)
                if prod_cands:
                    prod_query_used = prod_q2

            prod_cands = rerank_candidates(prod_cands, brand_domain, item_text=item, mode="product")

            # --- Nutrition candidates from Bing
            nutr_cands = bing_image_search_candidates(nutr_q1, max_results=args.max_results, pause_s=args.sleep)
            nutr_cands = filter_and_dedupe(nutr_cands)
            nutr_query_used = nutr_q1

            if not nutr_cands:
                nutr_cands = bing_image_search_candidates(nutr_q2, max_results=args.max_results, pause_s=args.sleep)
                nutr_cands = filter_and_dedupe(nutr_cands)
                if nutr_cands:
                    nutr_query_used = nutr_q2

            nutr_cands = rerank_candidates(nutr_cands, brand_domain, item_text=item, mode="nutrition")

            log("[%d/%d] item_id=%s | %s | %s" % (row_i, len(data_rows), item_id or "-", brand, item))
            log("  Product query: %s" % prod_query_used)
            log("  Nutrition query: %s" % nutr_query_used)

            # Vet + select
            prod_k, prod_vets, prod_sel, prod_status, prod_sel_idx, prod_sel_vr = select_with_vetting(
                model=model if args.use_gemini else None,
                mode="product",
                brand=brand, item=item, pack=pack,
                cands=prod_cands,
                k=K, v=V,
                accept_threshold=args.gemini_accept_threshold,
                reject_threshold=args.gemini_reject_threshold,
                log_gemini=args.log_gemini,
                image_timeout_s=args.image_timeout,
                max_image_bytes=max_image_bytes
            )

            # Determine whether to run AI vetting for nutrition labels (only for very-low-confidence cases).
            nutr_vetting_v = 0
            ai_trigger_reason = ""
            if args.use_gemini and nutr_cands:
                top_n = nutr_cands[0]
                top_title = (getattr(top_n, "page_title_fetched", "") or top_n.page_title or "").strip()
                top_brand_f = getattr(top_n, "_brand_fuzzy", 0)
                top_item_f = getattr(top_n, "_item_fuzzy", 0)

                # Trigger AI only when the host page title strongly matches the item but weakly matches the brand.
                if top_title and top_item_f >= 80 and top_brand_f < 35:
                    nutr_vetting_v = V
                    ai_trigger_reason = "item_without_brand_in_title"

            if ai_trigger_reason:
                log("  Nutrition AI vetting triggered: %s (v=%d)" % (ai_trigger_reason, nutr_vetting_v))


            nutr_k, nutr_vets, nutr_sel, nutr_status, nutr_sel_idx, nutr_sel_vr = select_with_vetting(
                model=model if args.use_gemini else None,
                mode="nutrition",
                brand=brand, item=item, pack=pack,
                cands=nutr_cands,
                k=K, v=nutr_vetting_v,
                accept_threshold=args.gemini_accept_threshold,
                reject_threshold=args.gemini_reject_threshold,
                log_gemini=args.log_gemini,
                image_timeout_s=args.image_timeout,
                max_image_bytes=max_image_bytes
            )

            # Selected fields (links only)
            prod_image_url = prod_sel.image_url if prod_sel is not None else ""
            prod_page_url = prod_sel.page_url if prod_sel is not None else ""
            prod_page_title = prod_sel.page_title if prod_sel is not None else ""

            nutr_image_url = nutr_sel.image_url if nutr_sel is not None else ""
            nutr_page_url = nutr_sel.page_url if nutr_sel is not None else ""
            nutr_page_title = ""
            nutr_title_source = ""
            nutr_brand_fuzzy = ""
            nutr_item_fuzzy = ""
            nutr_rank_score = ""
            if nutr_sel is not None:
                nutr_page_title = nutr_sel.page_title_fetched or nutr_sel.page_title or ""
                nutr_title_source = getattr(nutr_sel, "_title_used", "fetched" if nutr_sel.page_title_fetched else ("bing" if nutr_sel.page_title else ""))
                nutr_brand_fuzzy = str(getattr(nutr_sel, "_brand_fuzzy", ""))
                nutr_item_fuzzy = str(getattr(nutr_sel, "_item_fuzzy", ""))
                nutr_rank_score = str(getattr(nutr_sel, "score", ""))


            # Optional OCR on the selected nutrition label image (runs whenever flag is set + nutrition_image_url exists)
            nutr_ocr_conf = ""
            nutr_ocr_source_url = ""
            nutr_ocr_attempts = "0"
            nutr_ocr_dims = ""
            nutr_ocr_conf_notes = ""
            nutr_ocr_nut = ""
            nutr_ocr_ing = ""
            nutr_ocr_err = ""

            # OCR runs purely based on the presence of a selected nutrition_image_url (and the flag),
            # independent of any confidence score or AI vetting outcome.
            if args.ocr_nutrition and nutr_image_url:
                api_key = safe_strip(os.environ.get("GEMINI_API_KEY"))
                if not api_key:
                    nutr_ocr_err = "GEMINI_API_KEY not set"
                else:
                    max_ocr_bytes = int(args.ocr_max_image_mb * 1024 * 1024)
                    nutr_txt, ing_txt, conf, err, src_url, attempts, dims_str, conf_notes = run_nutrition_ocr(
                        nutr_image_url=nutr_image_url,
                        api_key=api_key,
                        model_name=args.gemini_model,
                        image_timeout_s=args.image_timeout,
                        ocr_timeout_s=int(args.ocr_timeout),
                        max_ocr_bytes=max_ocr_bytes,
                    )
                    nutr_ocr_nut = nutr_txt
                    nutr_ocr_ing = ing_txt
                    nutr_ocr_conf = conf
                    nutr_ocr_err = err
                    nutr_ocr_source_url = src_url
                    nutr_ocr_attempts = attempts
                    nutr_ocr_dims = dims_str
                    nutr_ocr_conf_notes = conf_notes


            # Final confidence scores (always defined)
            product_final_conf = product_confidence_from_candidate(prod_sel, prod_sel_vr)
            nutrition_final_conf = nutrition_confidence_from_candidate(nutr_sel, nutr_sel_vr, nutr_ocr_conf, nutr_ocr_err)

            # Combined confidence (robust to any unexpected type issues)
            pfc = product_final_conf if isinstance(product_final_conf, (int, float)) else 0
            nfc = nutrition_final_conf if isinstance(nutrition_final_conf, (int, float)) else 0
            combined_final_conf = int(round(0.55 * pfc + 0.45 * nfc))

            # Whether product + nutrition come from the same host page (useful for auditing)
            same_page = bool(strip_tracking(prod_page_url) and strip_tracking(nutr_page_url) and (strip_tracking(prod_page_url) == strip_tracking(nutr_page_url)))


            # Gemini vetting outputs for filtering/auditing (only populated when vetting was used).
            prod_g_verdict = prod_sel_vr.verdict if (prod_sel_vr and prod_sel_vr.used) else ""
            prod_g_conf = ("%.2f" % prod_sel_vr.confidence) if (prod_sel_vr and prod_sel_vr.used) else ""
            prod_g_reason = prod_sel_vr.reason if (prod_sel_vr and prod_sel_vr.used) else ""

            nutr_g_verdict = nutr_sel_vr.verdict if (nutr_sel_vr and nutr_sel_vr.used) else ""
            nutr_g_conf = ("%.2f" % nutr_sel_vr.confidence) if (nutr_sel_vr and nutr_sel_vr.used) else ""
            nutr_g_reason = nutr_sel_vr.reason if (nutr_sel_vr and nutr_sel_vr.used) else ""

            out_row = [
                item_id,
                brand,
                item,
                pack,

                prod_image_url,
                prod_page_url,
                prod_page_title,
                str(product_final_conf),
                prod_g_verdict,
                prod_g_conf,
                prod_g_reason,

                nutr_image_url,
                nutr_page_url,
                nutr_page_title,
                nutr_title_source,
                str(nutrition_final_conf),
                nutr_g_verdict,
                nutr_g_conf,
                nutr_g_reason,
                ai_trigger_reason,

                str(combined_final_conf),

                nutr_ocr_conf,
                nutr_ocr_source_url,
                nutr_ocr_attempts,
                nutr_ocr_dims,
                nutr_ocr_conf_notes,
                nutr_ocr_nut,
                nutr_ocr_ing,
                nutr_ocr_err,
            ]

            mw.writerow(out_row)
            mf.flush()

            log("  -> Product selected (%s idx=%s): %s" % (prod_status, prod_sel_idx, prod_image_url or "(none)"))
            log("  -> Nutrition selected (%s idx=%s): %s" % (nutr_status, nutr_sel_idx, nutr_image_url or "(none)"))
            log("  -> same_page_selected=%s" % same_page)

    log("Done. Manifest written to: %s" % args.manifest)


if __name__ == "__main__":
    main()
