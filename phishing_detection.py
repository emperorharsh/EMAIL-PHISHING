import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import re
import html
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
import joblib
from nltk.corpus import stopwords
from urllib.parse import urlparse
import requests
import time
from deep_translator import GoogleTranslator, MyMemoryTranslator
from langdetect import DetectorFactory, LangDetectException, detect

DetectorFactory.seed = 0

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan_history.db")
RETENTION_DAYS = 7

LANGUAGE_NAMES = {
    "af": "Afrikaans", "ar": "Arabic", "bg": "Bulgarian", "bn": "Bengali",
    "ca": "Catalan", "cs": "Czech", "cy": "Welsh", "da": "Danish",
    "de": "German", "el": "Greek", "en": "English", "es": "Spanish",
    "et": "Estonian", "fa": "Persian", "fi": "Finnish", "fr": "French",
    "gu": "Gujarati", "he": "Hebrew", "hi": "Hindi", "hr": "Croatian",
    "hu": "Hungarian", "id": "Indonesian", "it": "Italian", "ja": "Japanese",
    "kn": "Kannada", "ko": "Korean", "lt": "Lithuanian", "lv": "Latvian",
    "mk": "Macedonian", "ml": "Malayalam", "mr": "Marathi", "ne": "Nepali",
    "nl": "Dutch", "no": "Norwegian", "pa": "Punjabi", "pl": "Polish",
    "pt": "Portuguese", "ro": "Romanian", "ru": "Russian", "sk": "Slovak",
    "sl": "Slovenian", "so": "Somali", "sq": "Albanian", "sv": "Swedish",
    "sw": "Swahili", "ta": "Tamil", "te": "Telugu", "th": "Thai",
    "tl": "Tagalog", "tr": "Turkish", "uk": "Ukrainian", "ur": "Urdu",
    "vi": "Vietnamese", "zh-cn": "Chinese (Simplified)", "zh-tw": "Chinese (Traditional)",
}
# Load stopwords without downloading data at every startup
try:
    STOPWORDS = set(stopwords.words("english"))
except LookupError:
    STOPWORDS = {
        "a", "an", "the", "is", "are", "was", "were",
        "in", "on", "at", "to", "for", "of", "and",
        "or", "but", "with", "from", "by", "this",
        "that", "it", "your", "you", "we", "our"
    }

# Function to clean and process the email body
def clean_email_body(email_body):
    # Removing non-alphabetic characters
    email_body = re.sub(r'[^a-zA-Z\s]', '', email_body)
    # Lowercasing and removing stopwords
    email_body = ' '.join([word.lower() for word in email_body.split() if word.lower() not in STOPWORDS])
    return email_body

def extract_url_features(email_body):
    urls = re.findall(r'(https?://[^\s]+)', email_body)
    features = []

    for url in urls:
        parsed_url = urlparse(url)

        # Ensure numeric values are appended to the features list
        domain_length = len(parsed_url.netloc)  # Length of the domain
        path_length = len(parsed_url.path)  # Length of the path
        protocol = parsed_url.scheme  # Protocol (http/https)

        features.append(domain_length)
        features.append(path_length)

        # Check if the protocol is valid and append to features
        if protocol in ['http', 'https']:
            features.append(1)
        else:
            features.append(0)

        # Try to fetch the URL to check its status code
        try:
            response = requests.get(url, timeout=3)
            status_code = response.status_code
            features.append(status_code)
        except:
            features.append(0)  # If URL is not reachable, append 0

    # Return the mean of numeric values in the features list or 0 if empty
    return np.mean([f for f in features if isinstance(f, (int, float))]) if features else 0

# ----------------------------------------------------------------------------------
# Fraud risk heuristics (keyword/pattern based — no external calls, runs locally)
# ----------------------------------------------------------------------------------
FRAUD_SIGNAL_CATEGORIES = {
    "Advance-Fee / Inheritance Scam": [
        "inheritance", "next of kin", "unclaimed fund", "beneficiary", "estate of",
        "million dollars", "lottery winner", "claim your prize", "processing fee",
        "clearance fee", "diplomatic courier"
    ],
    "Financial / Payment Urgency": [
        "wire transfer", "bank account", "routing number", "gift card", "bitcoin",
        "crypto wallet", "western union", "moneygram", "urgent payment", "overdue invoice",
        "account suspended", "account will be closed", "verify your account"
    ],
    "Credential / Identity Harvesting": [
        "social security number", "ssn", "date of birth", "login credentials",
        "confirm your password", "update your billing", "verify your identity",
        "one time password", "otp code"
    ],
    "Pressure / Intimidation Tactics": [
        "act now", "immediate action required", "final notice", "legal action",
        "your account has been compromised", "within 24 hours", "failure to comply",
        "as soon as possible"
    ],
}

def extract_fraud_signals(email_body):
    """
    Lightweight, local, rule-based scan for common social-engineering / fraud
    language patterns. Returns an overall risk score (0-100) plus the specific
    categories and keyword hits that were matched, for analyst transparency.
    """
    text = email_body.lower()
    matched_categories = {}
    total_hits = 0

    for category, keywords in FRAUD_SIGNAL_CATEGORIES.items():
        hits = [kw for kw in keywords if kw in text]
        if hits:
            matched_categories[category] = hits
            total_hits += len(hits)

    # Extra signal: unusually high count of currency/urgency punctuation
    exclamation_density = text.count('!') / max(len(text.split()), 1)
    currency_mentions = len(re.findall(r'(\$|usd|inr|₹|€|eur)\s?\d', text))

    score = min(100, (total_hits * 12) + (currency_mentions * 8) + (exclamation_density * 100))

    if score >= 60:
        risk_level = "High"
    elif score >= 25:
        risk_level = "Medium"
    elif score > 0:
        risk_level = "Low"
    else:
        risk_level = "None"

    return {
        "score": round(score, 1),
        "risk_level": risk_level,
        "categories": matched_categories,
        "currency_mentions": currency_mentions,
    }


# ----------------------------------------------------------------------------------
# Multilingual text detection & translation to English
# ----------------------------------------------------------------------------------
def _chunk_text(text, max_chars=4500):
    """Split long text into chunks under max_chars without cutting words when possible."""
    if len(text) <= max_chars:
        return [text]
    chunks = []
    remaining = text
    while remaining:
        if len(remaining) <= max_chars:
            chunks.append(remaining)
            break
        split_at = remaining.rfind("\n", 0, max_chars)
        if split_at <= 0:
            split_at = remaining.rfind(" ", 0, max_chars)
        if split_at <= 0:
            split_at = max_chars
        chunks.append(remaining[:split_at])
        remaining = remaining[split_at:].lstrip()
    return chunks


def _translate_chunk(chunk, source_lang):
    """Translate a single chunk to English using gtx endpoint with deep-translator fallbacks."""
    last_error = None

    # 1. Google Translate GTX endpoint (avoids /m scraping rate limits)
    try:
        resp = requests.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "auto", "tl": "en", "dt": "t", "q": chunk},
            timeout=6,
        )
        if resp.status_code == 200:
            payload = resp.json()
            if payload and isinstance(payload[0], list):
                translated = "".join(seg[0] for seg in payload[0] if seg and seg[0])
                detected = payload[2] if len(payload) > 2 and isinstance(payload[2], str) else source_lang
                if translated:
                    return translated, detected
    except Exception as exc:
        last_error = exc

    # 2. Fallback: deep_translator GoogleTranslator
    try:
        result = GoogleTranslator(source="auto", target="en").translate(chunk)
        if result:
            return result, source_lang
    except Exception as exc:
        last_error = exc

    # 3. Fallback: MyMemoryTranslator (requires a known source language, max ~500 chars)
    if source_lang and source_lang != "unknown" and len(chunk) <= 500:
        try:
            result = MyMemoryTranslator(source=source_lang, target="en").translate(chunk)
            if result:
                return result, source_lang
        except Exception as exc:
            last_error = exc

    raise RuntimeError(str(last_error or "Translation failed"))


def translate_to_english(text):
    """
    Detect the language of `text` and translate non-English content to English.
    Returns a dict with translated_text, source_lang, source_lang_name,
    was_translated, and error.
    """
    if not text or not str(text).strip():
        return {
            "translated_text": text or "",
            "source_lang": "unknown",
            "source_lang_name": "Unknown",
            "was_translated": False,
            "error": None,
        }

    raw_text = str(text)
    try:
        detected_lang = detect(raw_text)
    except LangDetectException:
        detected_lang = "unknown"

    if detected_lang == "en":
        return {
            "translated_text": raw_text,
            "source_lang": "en",
            "source_lang_name": "English",
            "was_translated": False,
            "error": None,
        }

    # Skip translation if language couldn't be identified and text is purely ASCII (e.g. URL-only)
    if detected_lang == "unknown" and raw_text.isascii():
        return {
            "translated_text": raw_text,
            "source_lang": "unknown",
            "source_lang_name": "Unknown",
            "was_translated": False,
            "error": None,
        }

    try:
        translated_chunks = []
        refined_lang = detected_lang
        for chunk in _chunk_text(raw_text):
            if chunk.strip():
                translated_chunk, chunk_lang = _translate_chunk(chunk, detected_lang)
                translated_chunks.append(translated_chunk)
                if refined_lang == "unknown" and chunk_lang:
                    refined_lang = chunk_lang
        translated_text = " ".join(translated_chunks) if translated_chunks else raw_text
        lang_name = LANGUAGE_NAMES.get(
            refined_lang, refined_lang.upper() if refined_lang != "unknown" else "Unknown"
        )
        return {
            "translated_text": translated_text,
            "source_lang": refined_lang,
            "source_lang_name": lang_name,
            "was_translated": translated_text.strip() != raw_text.strip(),
            "error": None,
        }
    except Exception as exc:
        lang_name = LANGUAGE_NAMES.get(
            detected_lang, detected_lang.upper() if detected_lang != "unknown" else "Unknown"
        )
        return {
            "translated_text": raw_text,
            "source_lang": detected_lang,
            "source_lang_name": lang_name,
            "was_translated": False,
            "error": str(exc),
        }


EMAIL_COLUMN_CANDIDATES = [
    "email_body", "email_text", "email_content", "mail_body", "mail_text",
    "message_body", "email_message", "raw_email",
    "emails", "email", "messages", "message", "msg",
    "body", "text", "content", "mail", "description", "snippet", "subject",
]

LABEL_COLUMN_CANDIDATES = [
    "label", "labels", "target", "class", "category", "email_type",
    "is_phishing", "phishing", "spam", "status", "verdict", "type",
]

_NON_BODY_TOKENS = {
    "id", "from", "to", "sender", "recipient", "address", "date", "time",
    "timestamp", "label", "labels", "type", "class", "category", "status",
    "verdict", "score", "count", "length",
}


def _normalize_col_name(col):
    return re.sub(r'[^a-z0-9]+', '_', str(col).strip().lower()).strip('_')


def find_email_column(columns):
    """Find the most likely email-content column name from a DataFrame's columns."""
    col_list = list(columns)
    norm_to_orig = {}
    for col in col_list:
        norm = _normalize_col_name(col)
        if norm and norm not in norm_to_orig:
            norm_to_orig[norm] = col

    for candidate in EMAIL_COLUMN_CANDIDATES:
        if candidate in norm_to_orig:
            return norm_to_orig[candidate]

    # Substring fallback (prioritizing text/body/message/content over generic email/mail)
    for keyword in ("body", "message", "content", "text", "email", "mail"):
        for col in col_list:
            norm = _normalize_col_name(col)
            tokens = set(norm.split("_"))
            if keyword in norm and not (tokens & _NON_BODY_TOKENS):
                return col

    return None


def find_label_column(columns):
    """Find the most likely label/target column name from a DataFrame's columns."""
    col_list = list(columns)
    norm_to_orig = {}
    for col in col_list:
        norm = _normalize_col_name(col)
        if norm and norm not in norm_to_orig:
            norm_to_orig[norm] = col

    for candidate in LABEL_COLUMN_CANDIDATES:
        if candidate in norm_to_orig:
            return norm_to_orig[candidate]

    for keyword in ("label", "target", "phish", "spam", "class", "verdict"):
        for col in col_list:
            if keyword in _normalize_col_name(col):
                return col

    return None


def normalize_labels(series):
    """Map numeric or common string labels (e.g. 'Phishing Email' / 'Safe Email') to 1 / 0."""
    mapping = {
        "1": 1, "phishing": 1, "phishing email": 1, "phish": 1, "spam": 1,
        "fraud": 1, "scam": 1, "malicious": 1, "unsafe": 1, "true": 1, "yes": 1,
        "0": 0, "safe": 0, "safe email": 0, "ham": 0, "legitimate": 0,
        "benign": 0, "normal": 0, "not phishing": 0, "false": 0, "no": 0,
    }
    converted = []
    for val in series:
        if pd.isna(val):
            converted.append(np.nan)
            continue
        if isinstance(val, (int, float, np.integer, np.floating)) and val in (0, 1):
            converted.append(int(val))
            continue
        key = str(val).strip().lower()
        if key in mapping:
            converted.append(mapping[key])
        else:
            converted.append(val)
    return pd.Series(converted, index=series.index if isinstance(series, pd.Series) else None)


def read_csv_flexible(uploaded_file):
    """Read CSVs across common encodings and delimiters (comma, semicolon, tab)."""
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding=encoding)
            # If single column looks semicolon/tab delimited, retry with auto delimiter
            if len(df.columns) == 1 and any(sep in str(df.columns[0]) for sep in (";", "\t", "|")):
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, encoding=encoding, sep=None, engine="python")
            return df
        except UnicodeDecodeError:
            continue
        except pd.errors.ParserError:
            try:
                uploaded_file.seek(0)
                return pd.read_csv(uploaded_file, encoding=encoding, sep=None, engine="python")
            except Exception:
                continue
    uploaded_file.seek(0)
    return pd.read_csv(uploaded_file)


# Function to load and train the model
def train_model(data, translate_non_english=True, email_col=None, label_col=None):
    df = data.copy()
    resolved_email_col = email_col or find_email_column(df.columns) or "email_body"
    resolved_label_col = label_col or find_label_column(df.columns) or "label"
    raw_bodies = df[resolved_email_col].fillna("").astype(str)

    if translate_non_english:
        cache = {}
        translated_bodies = []
        for body in raw_bodies:
            if body not in cache:
                cache[body] = translate_to_english(body)["translated_text"]
            translated_bodies.append(cache[body])
        processed_bodies = pd.Series(translated_bodies, index=df.index)
    else:
        processed_bodies = raw_bodies

    # Clean and process email bodies
    df['cleaned_body'] = processed_bodies.apply(clean_email_body)
    df['url_features'] = raw_bodies.apply(extract_url_features)

    X = pd.concat([df['cleaned_body'], df['url_features']], axis=1)
    X.columns = ['email_body', 'url_features']
    y = normalize_labels(df[resolved_label_col])

    valid_mask = y.notna()
    X = X.loc[valid_mask]
    y = y.loc[valid_mask]

    # Use CountVectorizer for email body and concatenate URL features
    body_vectorizer = CountVectorizer()
    model = make_pipeline(body_vectorizer, MultinomialNB())

    # Train the model
    model.fit(X['email_body'], y)

    # Save the trained model
    joblib.dump(model, 'phishing_model.pkl')
    return model

# Function to predict phishing
def predict_phishing(model, email_body, original_body=None):
    # Clean and process the email body and extract URL features from original text
    cleaned_body = clean_email_body(email_body)
    url_source = original_body if original_body is not None else email_body
    url_features = extract_url_features(url_source)
    X = pd.DataFrame([[cleaned_body, url_features]], columns=['email_body', 'url_features'])

    # Predict using the trained model
    prediction = model.predict(X['email_body'])
    return 'Phishing' if prediction[0] == 1 else 'Safe'


# ----------------------------------------------------------------------------------
# STREAMLIT INTERFACE (UI ONLY — no logic above this line was changed)
# ----------------------------------------------------------------------------------

def inject_css():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700;800&family=Share+Tech+Mono&display=swap');

        html, body, [class*="css"] {
            font-family: 'JetBrains Mono', monospace;
        }

        :root {
            --bg-deep: #05080a;
            --bg-panel: #0b1116;
            --bg-panel-2: #0e161c;
            --neon-green: #00ff9d;
            --neon-cyan: #00e5ff;
            --neon-red: #ff2e63;
            --neon-amber: #ffb800;
            --grid-line: rgba(0, 255, 157, 0.07);
            --text-dim: #6b8a80;
        }

        .stApp {
            background:
                linear-gradient(var(--grid-line) 1px, transparent 1px),
                linear-gradient(90deg, var(--grid-line) 1px, transparent 1px),
                radial-gradient(circle at 15% 0%, #0d2620 0%, var(--bg-deep) 45%),
                var(--bg-deep);
            background-size: 34px 34px, 34px 34px, 100% 100%, 100%;
        }

        #MainMenu, footer, header {visibility: hidden;}

        .block-container {
            padding-top: 1.5rem;
            max-width: 1100px;
        }

        /* ---- Terminal header banner ---- */
        .term-banner {
            border: 1px solid rgba(0,255,157,0.35);
            background: linear-gradient(180deg, rgba(0,255,157,0.06), rgba(0,0,0,0));
            border-radius: 6px;
            padding: 18px 22px;
            margin-bottom: 22px;
            position: relative;
            box-shadow: 0 0 25px rgba(0,255,157,0.08), inset 0 0 40px rgba(0,255,157,0.03);
        }
        .term-banner::before {
            content: "● ● ●";
            position: absolute;
            top: 10px;
            left: 16px;
            color: #ff5f56;
            letter-spacing: 6px;
            font-size: 10px;
            opacity: 0.7;
        }
        .term-title {
            margin-top: 14px;
            font-size: 26px;
            font-weight: 800;
            letter-spacing: 1px;
            color: var(--neon-green);
            text-shadow: 0 0 12px rgba(0,255,157,0.5);
        }
        .term-sub {
            font-family: 'Share Tech Mono', monospace;
            color: var(--text-dim);
            font-size: 13px;
            margin-top: 4px;
            letter-spacing: 0.5px;
        }
        .blink-cursor::after {
            content: "█";
            color: var(--neon-green);
            animation: blink 1s steps(1) infinite;
            margin-left: 4px;
        }
        @keyframes blink { 50% { opacity: 0; } }

        /* ---- Status pill ---- */
        .status-row { display: flex; gap: 10px; margin-top: 12px; flex-wrap: wrap; }
        .pill {
            font-size: 11px;
            padding: 4px 10px;
            border-radius: 3px;
            border: 1px solid rgba(0,255,157,0.3);
            color: var(--neon-green);
            background: rgba(0,255,157,0.05);
            letter-spacing: 0.5px;
        }
        .pill.warn { color: var(--neon-amber); border-color: rgba(255,184,0,0.35); background: rgba(255,184,0,0.05); }
        .pill.err { color: var(--neon-red); border-color: rgba(255,46,99,0.35); background: rgba(255,46,99,0.05); }

        /* ---- Section labels ---- */
        .sec-label {
            font-size: 12px;
            letter-spacing: 2px;
            color: var(--neon-cyan);
            text-transform: uppercase;
            border-bottom: 1px solid rgba(0,229,255,0.2);
            padding-bottom: 6px;
            margin: 28px 0 14px 0;
            font-weight: 700;
        }
        .sec-label::before { content: "// "; color: var(--text-dim); }

        /* ---- Panels ---- */
        .panel {
            background: var(--bg-panel);
            border: 1px solid rgba(0,255,157,0.15);
            border-radius: 6px;
            padding: 18px 20px;
            margin-bottom: 16px;
        }

        /* ---- Streamlit widget overrides ---- */
        textarea, .stTextArea textarea {
            background-color: var(--bg-panel-2) !important;
            color: #d6ffe9 !important;
            border: 1px solid rgba(0,255,157,0.25) !important;
            font-family: 'JetBrains Mono', monospace !important;
            border-radius: 4px !important;
        }
        textarea:focus {
            border: 1px solid var(--neon-green) !important;
            box-shadow: 0 0 12px rgba(0,255,157,0.25) !important;
        }

        .stButton > button {
            background: linear-gradient(180deg, #0e2a22, #081a15);
            color: var(--neon-green);
            border: 1px solid var(--neon-green);
            border-radius: 4px;
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            letter-spacing: 1px;
            padding: 10px 22px;
            text-transform: uppercase;
            font-size: 12px;
            transition: all 0.15s ease;
        }
        .stButton > button:hover {
            background: var(--neon-green);
            color: #001410;
            box-shadow: 0 0 20px rgba(0,255,157,0.55);
        }

        [data-testid="stFileUploader"] {
            background: var(--bg-panel-2);
            border: 1px dashed rgba(0,229,255,0.35);
            border-radius: 6px;
            padding: 10px;
        }

        [data-testid="stFileUploader"] label {
            color: var(--neon-cyan) !important;
        }

        /* ---- Result readouts ---- */
        .result-box {
            border-radius: 6px;
            padding: 18px 20px;
            font-size: 15px;
            font-weight: 700;
            letter-spacing: 0.5px;
            margin-top: 14px;
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .result-safe {
            background: rgba(0,255,157,0.07);
            border: 1px solid var(--neon-green);
            color: var(--neon-green);
            box-shadow: 0 0 20px rgba(0,255,157,0.15);
        }
        .result-phish {
            background: rgba(255,46,99,0.08);
            border: 1px solid var(--neon-red);
            color: var(--neon-red);
            box-shadow: 0 0 20px rgba(255,46,99,0.2);
            animation: pulse-red 1.4s infinite;
        }
        @keyframes pulse-red {
            0%, 100% { box-shadow: 0 0 12px rgba(255,46,99,0.2); }
            50% { box-shadow: 0 0 28px rgba(255,46,99,0.45); }
        }

        .log-line {
            font-family: 'Share Tech Mono', monospace;
            font-size: 12px;
            color: var(--text-dim);
            margin-top: 8px;
        }
        .log-line span { color: var(--neon-green); }

        hr { border-color: rgba(0,255,157,0.12) !important; }

        /* ---- Tabs ---- */
        .stTabs [data-baseweb="tab-list"] {
            gap: 4px;
            border-bottom: 1px solid rgba(0,255,157,0.15);
        }
        .stTabs [data-baseweb="tab"] {
            background: var(--bg-panel-2);
            border: 1px solid rgba(0,255,157,0.12);
            border-bottom: none;
            border-radius: 4px 4px 0 0;
            color: var(--text-dim);
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            letter-spacing: 0.5px;
            padding: 8px 16px;
        }
        .stTabs [aria-selected="true"] {
            color: var(--neon-green) !important;
            border-color: rgba(0,255,157,0.4) !important;
            box-shadow: inset 0 -2px 0 var(--neon-green);
        }

        /* ---- Fraud risk gauge ---- */
        .gauge-wrap { margin-top: 10px; }
        .gauge-track {
            width: 100%;
            height: 10px;
            background: rgba(255,255,255,0.06);
            border-radius: 5px;
            overflow: hidden;
            border: 1px solid rgba(255,255,255,0.08);
        }
        .gauge-fill {
            height: 100%;
            border-radius: 5px;
            transition: width 0.5s ease;
        }
        .gauge-fill.low { background: linear-gradient(90deg, var(--neon-green), #6fffcf); }
        .gauge-fill.medium { background: linear-gradient(90deg, var(--neon-amber), #ffd76a); }
        .gauge-fill.high { background: linear-gradient(90deg, var(--neon-red), #ff7a9c); }
        .gauge-fill.none { background: rgba(255,255,255,0.15); }
        .gauge-label {
            display: flex;
            justify-content: space-between;
            font-size: 11px;
            color: var(--text-dim);
            margin-top: 6px;
            font-family: 'Share Tech Mono', monospace;
        }

        /* ---- Fraud category chip ---- */
        .chip {
            display: inline-block;
            font-size: 11px;
            padding: 3px 9px;
            margin: 3px 4px 0 0;
            border-radius: 3px;
            border: 1px solid rgba(255,184,0,0.35);
            color: var(--neon-amber);
            background: rgba(255,184,0,0.06);
        }

        /* ---- Metric mini cards ---- */
        .metric-row { display: flex; gap: 12px; flex-wrap: wrap; margin-top: 10px; }
        .metric-card {
            flex: 1;
            min-width: 140px;
            background: var(--bg-panel-2);
            border: 1px solid rgba(0,229,255,0.15);
            border-radius: 6px;
            padding: 12px 14px;
        }
        .metric-card .m-label {
            font-size: 10px;
            letter-spacing: 1px;
            color: var(--text-dim);
            text-transform: uppercase;
        }
        .metric-card .m-value {
            font-size: 20px;
            font-weight: 800;
            color: var(--neon-cyan);
            margin-top: 4px;
        }

        /* ---- Dataframe container ---- */
        [data-testid="stDataFrame"] {
            border: 1px solid rgba(0,255,157,0.15);
            border-radius: 6px;
        }
    </style>
    """, unsafe_allow_html=True)


def render_fraud_gauge(fraud_result):
    level_class = fraud_result["risk_level"].lower()
    st.markdown(f"""
    <div class="gauge-wrap">
        <div class="gauge-track">
            <div class="gauge-fill {level_class}" style="width:{fraud_result['score']}%;"></div>
        </div>
        <div class="gauge-label">
            <span>FRAUD RISK SCORE</span>
            <span>{fraud_result['score']}/100 — {fraud_result['risk_level'].upper()}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if fraud_result["categories"]:
        chips = "".join([f'<span class="chip">{cat} ({len(kws)})</span>' for cat, kws in fraud_result["categories"].items()])
        st.markdown(f'<div style="margin-top:10px;">{chips}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="log-line"><span>[OK]</span> No fraud/social-engineering keyword patterns matched.</div>', unsafe_allow_html=True)


def clear_single_scan():
    """Callback to clear the single-email text area and previous scan output."""
    st.session_state["single_email"] = ""
    st.session_state["last_scan_result"] = None


def clear_bulk_scan():
    """Callback to reset the bulk CSV uploader and previous batch results."""
    st.session_state["bulk_uploader_key"] = st.session_state.get("bulk_uploader_key", 0) + 1
    st.session_state["last_bulk_results"] = None


# ----------------------------------------------------------------------------------
# SQLite persistence layer (7-day / 1-week rolling history retention)
# ----------------------------------------------------------------------------------
@contextmanager
def _get_db_conn(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _prune_old_records(conn, days=RETENTION_DAYS, now=None):
    ref_time = now if now is not None else datetime.now()
    cutoff = (ref_time - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
    conn.execute("DELETE FROM email_scans WHERE scanned_at < ?", (cutoff,))
    conn.execute("DELETE FROM csv_scans WHERE scanned_at < ?", (cutoff,))


def init_db(db_path=DB_PATH, now=None):
    """Initialize SQLite tables and enforce 7-day history retention."""
    with _get_db_conn(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS email_scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scanned_at TEXT NOT NULL,
                scan_source TEXT NOT NULL,
                source_language TEXT,
                email_snippet TEXT,
                translated_snippet TEXT,
                phishing_verdict TEXT,
                fraud_risk_score REAL,
                fraud_risk_level TEXT,
                url_signal_score REAL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS csv_scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scanned_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                email_column TEXT,
                total_emails INTEGER NOT NULL,
                phishing_count INTEGER NOT NULL,
                safe_count INTEGER NOT NULL,
                high_fraud_count INTEGER NOT NULL,
                languages TEXT
            )
        """)
        _prune_old_records(conn, days=RETENTION_DAYS, now=now)
        conn.commit()


def prune_old_history(db_path=DB_PATH, days=RETENTION_DAYS, now=None):
    """Delete scan records older than `days` (default 7 days / 1 week)."""
    with _get_db_conn(db_path) as conn:
        _prune_old_records(conn, days=days, now=now)
        conn.commit()


def save_email_scans(records, db_path=DB_PATH, now=None):
    """Persist one or more scanned email records and prune records older than 7 days."""
    if not records:
        return
    default_ts = (now if now is not None else datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    rows = [
        (
            rec.get("scanned_at", default_ts),
            rec.get("scan_source", "Single Email"),
            rec.get("source_language", "Unknown"),
            rec.get("email_snippet", ""),
            rec.get("translated_snippet", ""),
            rec.get("phishing_verdict", "Unknown"),
            rec.get("fraud_risk_score", 0.0),
            rec.get("fraud_risk_level", "None"),
            rec.get("url_signal_score"),
        )
        for rec in records
    ]
    with _get_db_conn(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO email_scans (
                scanned_at, scan_source, source_language, email_snippet,
                translated_snippet, phishing_verdict, fraud_risk_score,
                fraud_risk_level, url_signal_score
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        _prune_old_records(conn, days=RETENTION_DAYS, now=now)
        conn.commit()


def save_csv_scan(record, db_path=DB_PATH, now=None):
    """Persist a bulk CSV scan summary and prune records older than 7 days."""
    default_ts = (now if now is not None else datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    with _get_db_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO csv_scans (
                scanned_at, filename, email_column, total_emails,
                phishing_count, safe_count, high_fraud_count, languages
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.get("scanned_at", default_ts),
                record.get("filename", "uploaded.csv"),
                record.get("email_column", ""),
                int(record.get("total_emails", 0)),
                int(record.get("phishing_count", 0)),
                int(record.get("safe_count", 0)),
                int(record.get("high_fraud_count", 0)),
                record.get("languages", ""),
            ),
        )
        _prune_old_records(conn, days=RETENTION_DAYS, now=now)
        conn.commit()


def load_email_history(db_path=DB_PATH, now=None):
    """Load all email scan records from the past 7 days (newest first)."""
    with _get_db_conn(db_path) as conn:
        _prune_old_records(conn, days=RETENTION_DAYS, now=now)
        conn.commit()
        return pd.read_sql_query(
            """
            SELECT scanned_at, scan_source, source_language, email_snippet,
                   translated_snippet, phishing_verdict, fraud_risk_score,
                   fraud_risk_level, url_signal_score
            FROM email_scans
            ORDER BY scanned_at DESC, id DESC
            """,
            conn,
        )


def load_csv_history(db_path=DB_PATH, now=None):
    """Load all CSV file scan summaries from the past 7 days (newest first)."""
    with _get_db_conn(db_path) as conn:
        _prune_old_records(conn, days=RETENTION_DAYS, now=now)
        conn.commit()
        return pd.read_sql_query(
            """
            SELECT scanned_at, filename, email_column, total_emails,
                   phishing_count, safe_count, high_fraud_count, languages
            FROM csv_scans
            ORDER BY scanned_at DESC, id DESC
            """,
            conn,
        )


def clear_all_history(db_path=DB_PATH):
    """Delete all stored scan history from the SQLite database."""
    with _get_db_conn(db_path) as conn:
        conn.execute("DELETE FROM email_scans")
        conn.execute("DELETE FROM csv_scans")
        conn.commit()


def main():
    st.set_page_config(page_title="Phishing Detection // SOC Console", page_icon="🛡️", layout="wide")
    inject_css()
    init_db()

    # ---- Terminal-style header banner ----
    st.markdown("""
    <div class="term-banner">
        <div class="term-title">🛡️ AI-POWERED PHISHING & FRAUD DETECTION SYSTEM<span class="blink-cursor"></span></div>
        <div class="term-sub">root@soc-console:~$ email_threat_analysis --module=nlp+url-heuristics+multilingual+sqlite</div>
        <div class="status-row">
            <span class="pill">● ENGINE: NAIVE-BAYES</span>
            <span class="pill">● FEATURES: NLP + URL</span>
            <span class="pill">● LANGUAGES: ALL (AUTO-TRANSLATE → EN)</span>
            <span class="pill">● DB: SQLITE (7-DAY RETENTION)</span>
            <span class="pill warn">● MODE: LIVE ANALYSIS</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ---- Model status ----
    st.markdown('<div class="sec-label">Model Status</div>', unsafe_allow_html=True)
    try:
        model = joblib.load('phishing_model.pkl')
        st.markdown("""
        <div class="panel">
            <span class="pill">✔ MODEL LOADED</span>
            <div class="log-line"><span>[OK]</span> phishing_model.pkl deserialized and ready for inference.</div>
        </div>
        """, unsafe_allow_html=True)
    except Exception:
        model = None
        st.markdown("""
        <div class="panel">
            <span class="pill err">✖ NO MODEL FOUND</span>
            <div class="log-line"><span>[WARN]</span> No trained model detected. Upload a labeled dataset below to train one.</div>
        </div>
        """, unsafe_allow_html=True)

    # ---- Session state initialization ----
    if "last_scan_result" not in st.session_state:
        st.session_state.last_scan_result = None
    if "last_bulk_results" not in st.session_state:
        st.session_state.last_bulk_results = None
    if "bulk_uploader_key" not in st.session_state:
        st.session_state.bulk_uploader_key = 0
    if "train_success" not in st.session_state:
        st.session_state.train_success = False

    tab_scan, tab_bulk, tab_history, tab_train = st.tabs(
        ["🔍 THREAT SCAN", "📦 BULK CSV SCAN", "🗂 SCAN HISTORY", "🧠 MODEL TRAINING"]
    )

    # ============================ TAB 1: Single email scan (phishing + fraud) ============================
    with tab_scan:
        st.markdown('<div class="sec-label">Email Analysis Console</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        email_input = st.text_area(
            "PASTE RAW EMAIL BODY BELOW (ANY LANGUAGE):",
            height=200,
            placeholder="> paste suspicious email content in any language here...",
            key="single_email",
        )
        col_scan, col_clear = st.columns([1, 1])
        with col_scan:
            scan_clicked = st.button("▶ RUN THREAT SCAN", width="stretch")
        with col_clear:
            st.button(
                "🧹 CLEAR / REMOVE EARLIER CONTENT",
                on_click=clear_single_scan,
                width="stretch",
                key="clear_single_btn",
            )
        st.markdown('</div>', unsafe_allow_html=True)

        if scan_clicked:
            if email_input and email_input.strip():
                with st.spinner("Analyzing payload... detecting language, translating, & running NLP + URL heuristics..."):
                    translation = translate_to_english(email_input)
                    analysis_text = translation["translated_text"]
                    fraud_result = extract_fraud_signals(analysis_text)
                    url_feat = extract_url_features(email_input)

                    if model is not None:
                        time.sleep(0.2)
                        phishing_result = predict_phishing(model, analysis_text, original_body=email_input)
                    else:
                        phishing_result = "Unknown"

                st.session_state.last_scan_result = {
                    "translation": translation,
                    "fraud_result": fraud_result,
                    "phishing_result": phishing_result,
                    "url_feat": url_feat,
                }

                # --- Log to SQLite database (7-day retention) ---
                save_email_scans([{
                    "scanned_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "scan_source": "Single Email",
                    "source_language": translation["source_lang_name"],
                    "email_snippet": (email_input[:80] + "...") if len(email_input) > 80 else email_input,
                    "translated_snippet": (analysis_text[:80] + "...") if len(analysis_text) > 80 else analysis_text,
                    "phishing_verdict": phishing_result,
                    "fraud_risk_score": fraud_result["score"],
                    "fraud_risk_level": fraud_result["risk_level"],
                    "url_signal_score": round(url_feat, 1),
                }])
            else:
                st.session_state.last_scan_result = None
                st.markdown("""
                <div class="log-line"><span>[WARN]</span> No input detected. Paste an email body before running the scan.</div>
                """, unsafe_allow_html=True)

        if st.session_state.last_scan_result is not None:
            res = st.session_state.last_scan_result
            translation = res["translation"]
            fraud_result = res["fraud_result"]
            phishing_result = res["phishing_result"]
            url_feat = res["url_feat"]

            # --- Language / translation info ---
            if translation["error"]:
                safe_err = html.escape(translation["error"])
                st.markdown(
                    f'<div class="log-line"><span>[WARN]</span> Auto-translation unavailable ({safe_err}); scanned original text.</div>',
                    unsafe_allow_html=True,
                )
            elif translation["was_translated"]:
                safe_lang = html.escape(translation["source_lang_name"])
                safe_translated = html.escape(translation["translated_text"])
                st.markdown(f"""
                <div class="panel">
                    <span class="pill">🌐 TRANSLATED: {safe_lang.upper()} → ENGLISH</span>
                    <div class="log-line" style="margin-top:10px; color:#d6ffe9; white-space:pre-wrap;">{safe_translated}</div>
                </div>
                """, unsafe_allow_html=True)

            # --- Phishing verdict ---
            if phishing_result == 'Phishing':
                st.markdown("""
                <div class="result-box result-phish">⚠ THREAT DETECTED — CLASSIFICATION: PHISHING</div>
                <div class="log-line"><span>[ALERT]</span> Recommend quarantine and further header/URL inspection.</div>
                """, unsafe_allow_html=True)
            elif phishing_result == 'Safe':
                st.markdown("""
                <div class="result-box result-safe">✔ NO PHISHING INDICATORS — CLASSIFICATION: SAFE</div>
                <div class="log-line"><span>[OK]</span> No indicators of phishing found in this sample.</div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="result-box result-phish">✖ NO MODEL LOADED — PHISHING CHECK SKIPPED</div>
                """, unsafe_allow_html=True)

            # --- Fraud risk gauge ---
            st.subheader("Fraud Risk Assessment")
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            render_fraud_gauge(fraud_result)
            st.markdown('</div>', unsafe_allow_html=True)

            # --- Combined metrics row ---
            st.markdown(f"""
            <div class="metric-row">
                <div class="metric-card"><div class="m-label">Detected Language</div><div class="m-value">{html.escape(translation['source_lang_name'])}</div></div>
                <div class="metric-card"><div class="m-label">Phishing Verdict</div><div class="m-value">{phishing_result}</div></div>
                <div class="metric-card"><div class="m-label">Fraud Risk</div><div class="m-value">{fraud_result['risk_level']}</div></div>
                <div class="metric-card"><div class="m-label">URL Signal Score</div><div class="m-value">{round(url_feat, 1)}</div></div>
            </div>
            """, unsafe_allow_html=True)

    # ============================ TAB 2: Bulk CSV scan ============================
    with tab_bulk:
        st.markdown('<div class="sec-label">Bulk Email Batch Scan</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.write(
            "Upload a CSV containing emails (auto-detects columns like `email_body`, `emails`, `email_text`, "
            "`message`, `body`, `text`, `content`, etc., and translates non-English text to English)."
        )
        bulk_file = st.file_uploader(
            "SELECT BATCH FILE (.csv)",
            type="csv",
            key=f"bulk_csv_{st.session_state.bulk_uploader_key}",
        )

        bulk_data = None
        selected_bulk_col = None
        if bulk_file is not None:
            try:
                bulk_data = read_csv_flexible(bulk_file)
                cols = list(bulk_data.columns)
                if cols:
                    detected_col = find_email_column(cols)
                    if detected_col is not None:
                        st.markdown(
                            f'<div class="log-line"><span>[INFO]</span> Auto-detected email column: <span>{html.escape(str(detected_col))}</span> ({len(bulk_data)} rows)</div>',
                            unsafe_allow_html=True,
                        )
                        default_idx = cols.index(detected_col)
                    else:
                        st.markdown(
                            f'<div class="log-line"><span>[WARN]</span> Could not auto-detect an email column from {html.escape(str(cols))}. Select the column below.</div>',
                            unsafe_allow_html=True,
                        )
                        default_idx = 0
                    selected_bulk_col = st.selectbox(
                        "EMAIL CONTENT COLUMN:",
                        cols,
                        index=default_idx,
                        key=f"bulk_col_{st.session_state.bulk_uploader_key}",
                    )
                else:
                    st.markdown('<div class="log-line"><span>[ERROR]</span> Uploaded CSV has no columns.</div>', unsafe_allow_html=True)
            except Exception as exc:
                st.markdown(
                    f'<div class="log-line"><span>[ERROR]</span> Failed to read CSV: {html.escape(str(exc))}</div>',
                    unsafe_allow_html=True,
                )

        col_bulk_run, col_bulk_clear = st.columns([1, 1])
        with col_bulk_run:
            run_bulk = st.button("▶ RUN BATCH SCAN", width="stretch")
        with col_bulk_clear:
            st.button(
                "🧹 CLEAR BATCH / UPLOAD NEW CSV",
                on_click=clear_bulk_scan,
                width="stretch",
                key="clear_bulk_btn",
            )
        st.markdown('</div>', unsafe_allow_html=True)

        if run_bulk:
            if bulk_data is not None and selected_bulk_col is not None:
                bodies = bulk_data[selected_bulk_col].fillna("").astype(str).tolist()
                total_rows = len(bodies)
                progress_bar = st.progress(0, text="Translating and scanning emails...")
                translation_cache = {}
                results = []

                for idx, body in enumerate(bodies):
                    if body not in translation_cache:
                        translation_cache[body] = translate_to_english(body)
                    tr = translation_cache[body]
                    analysis_text = tr["translated_text"]

                    fr = extract_fraud_signals(analysis_text)
                    verdict = (
                        predict_phishing(model, analysis_text, original_body=body)
                        if model is not None
                        else "Unknown"
                    )
                    results.append({
                        "source_language": tr["source_lang_name"],
                        "email_snippet": (body[:80] + "...") if len(body) > 80 else body,
                        "translated_snippet": (analysis_text[:80] + "...") if len(analysis_text) > 80 else analysis_text,
                        "phishing_verdict": verdict,
                        "fraud_risk_score": fr["score"],
                        "fraud_risk_level": fr["risk_level"],
                    })
                    if total_rows > 0:
                        progress_bar.progress((idx + 1) / total_rows, text=f"Scanned {idx + 1}/{total_rows} emails...")

                progress_bar.empty()
                results_df = pd.DataFrame(results)
                st.session_state.last_bulk_results = results_df

                # --- Persist CSV batch summary & scanned email rows to SQLite ---
                batch_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                csv_filename = getattr(bulk_file, "name", "uploaded.csv")
                phish_cnt = int((results_df["phishing_verdict"] == "Phishing").sum()) if not results_df.empty else 0
                safe_cnt = int((results_df["phishing_verdict"] == "Safe").sum()) if not results_df.empty else 0
                high_fr_cnt = int((results_df["fraud_risk_level"] == "High").sum()) if not results_df.empty else 0
                langs = ", ".join(sorted(set(results_df["source_language"].dropna().astype(str)))) if not results_df.empty else ""

                save_csv_scan({
                    "scanned_at": batch_ts,
                    "filename": csv_filename,
                    "email_column": str(selected_bulk_col),
                    "total_emails": len(results_df),
                    "phishing_count": phish_cnt,
                    "safe_count": safe_cnt,
                    "high_fraud_count": high_fr_cnt,
                    "languages": langs,
                })
                save_email_scans([
                    {
                        "scanned_at": batch_ts,
                        "scan_source": f"CSV: {csv_filename}",
                        "source_language": r["source_language"],
                        "email_snippet": r["email_snippet"],
                        "translated_snippet": r["translated_snippet"],
                        "phishing_verdict": r["phishing_verdict"],
                        "fraud_risk_score": r["fraud_risk_score"],
                        "fraud_risk_level": r["fraud_risk_level"],
                        "url_signal_score": None,
                    }
                    for r in results
                ])
            elif bulk_file is None:
                st.markdown('<div class="log-line"><span>[WARN]</span> Please upload a CSV file first.</div>', unsafe_allow_html=True)

        if st.session_state.last_bulk_results is not None:
            results_df = st.session_state.last_bulk_results
            st.markdown('<div class="log-line"><span>[OK]</span> Batch scan complete.</div>', unsafe_allow_html=True)
            st.dataframe(results_df, width="stretch")
            csv_out = results_df.to_csv(index=False).encode('utf-8-sig')
            st.download_button("⬇ DOWNLOAD RESULTS (.csv)", csv_out, "batch_scan_results.csv", "text/csv")

    # ============================ TAB 3: Scan history (SQLite, 7-day retention) ============================
    with tab_history:
        st.markdown('<div class="sec-label">Database Scan History (Last 7 Days)</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown(
            '<div class="log-line"><span>[DB]</span> Stored locally in <span>scan_history.db</span>. Records older than <span>7 days (1 week)</span> are automatically removed.</div>',
            unsafe_allow_html=True,
        )

        hist_df = load_email_history()
        csv_hist_df = load_csv_history()

        if not hist_df.empty or not csv_hist_df.empty:
            total_emails = len(hist_df)
            total_csvs = len(csv_hist_df)
            phishing_count = int((hist_df["phishing_verdict"] == "Phishing").sum()) if not hist_df.empty else 0
            high_fraud_count = int((hist_df["fraud_risk_level"] == "High").sum()) if not hist_df.empty else 0
            st.markdown(f"""
            <div class="metric-row">
                <div class="metric-card"><div class="m-label">Emails (7 Days)</div><div class="m-value">{total_emails}</div></div>
                <div class="metric-card"><div class="m-label">CSV Files (7 Days)</div><div class="m-value">{total_csvs}</div></div>
                <div class="metric-card"><div class="m-label">Phishing Flags</div><div class="m-value">{phishing_count}</div></div>
                <div class="metric-card"><div class="m-label">High Fraud Risk</div><div class="m-value">{high_fraud_count}</div></div>
            </div>
            """, unsafe_allow_html=True)

            if not csv_hist_df.empty:
                st.subheader("Uploaded CSV File Scans (Last 7 Days)")
                st.dataframe(csv_hist_df, width="stretch")
                csv_files_export = csv_hist_df.to_csv(index=False).encode('utf-8-sig')
                st.download_button("⬇ EXPORT CSV FILE HISTORY (.csv)", csv_files_export, "csv_scan_history.csv", "text/csv")

            if not hist_df.empty:
                st.subheader("Scanned Emails History (Last 7 Days)")
                source_filter = st.radio(
                    "FILTER BY SOURCE:",
                    ["All", "Single Email Only", "CSV Emails Only"],
                    horizontal=True,
                    key="history_source_filter",
                )
                if source_filter == "Single Email Only":
                    filtered_df = hist_df[hist_df["scan_source"] == "Single Email"]
                elif source_filter == "CSV Emails Only":
                    filtered_df = hist_df[hist_df["scan_source"].str.startswith("CSV:", na=False)]
                else:
                    filtered_df = hist_df

                st.dataframe(filtered_df, width="stretch")
                csv_hist = filtered_df.to_csv(index=False).encode('utf-8-sig')
                st.download_button("⬇ EXPORT EMAIL HISTORY (.csv)", csv_hist, "email_scan_history.csv", "text/csv")

            if st.button("🗑 CLEAR DATABASE HISTORY", key="clear_db_history_btn"):
                clear_all_history()
                st.rerun()
        else:
            st.markdown('<div class="log-line"><span>[INFO]</span> No scans recorded in the last 7 days.</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ============================ TAB 4: Model training ============================
    with tab_train:
        st.markdown('<div class="sec-label">Model Training // Optional</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.write("Upload a labeled CSV (auto-detects email columns like `email_body`, `emails`, `email_text`, `message` and label columns like `label`, `email_type`, `target`, `class`).")
        uploaded_file = st.file_uploader("SELECT DATASET (.csv)", type="csv", key="train_csv")
        auto_translate_train = st.checkbox(
            "Auto-translate non-English training rows to English",
            value=True,
            key="auto_translate_train",
        )

        if st.session_state.train_success:
            st.markdown("""
            <div class="result-box result-safe">✔ MODEL TRAINED & SAVED SUCCESSFULLY</div>
            """, unsafe_allow_html=True)
            st.session_state.train_success = False

        if uploaded_file is not None:
            try:
                data = read_csv_flexible(uploaded_file)
                train_cols = list(data.columns)
                detected_email_col = find_email_column(train_cols)
                detected_label_col = find_label_column(train_cols)

                if len(train_cols) >= 2:
                    col_t1, col_t2 = st.columns(2)
                    with col_t1:
                        selected_train_email_col = st.selectbox(
                            "EMAIL COLUMN:",
                            train_cols,
                            index=train_cols.index(detected_email_col) if detected_email_col in train_cols else 0,
                            key="train_email_col",
                        )
                    with col_t2:
                        default_lbl_idx = (
                            train_cols.index(detected_label_col)
                            if detected_label_col in train_cols
                            else (1 if len(train_cols) > 1 else 0)
                        )
                        selected_train_label_col = st.selectbox(
                            "LABEL COLUMN:",
                            train_cols,
                            index=default_lbl_idx,
                            key="train_label_col",
                        )

                    st.markdown(
                        f'<div class="log-line"><span>[INFO]</span> Dataset loaded ({len(data)} rows). Email: <span>{html.escape(str(selected_train_email_col))}</span>, Label: <span>{html.escape(str(selected_train_label_col))}</span>.</div>',
                        unsafe_allow_html=True,
                    )
                    if st.button("▶ TRAIN & SAVE MODEL", key="train_btn"):
                        with st.spinner("Training model on uploaded dataset..."):
                            train_model(
                                data,
                                translate_non_english=auto_translate_train,
                                email_col=selected_train_email_col,
                                label_col=selected_train_label_col,
                            )
                        st.session_state.train_success = True
                        st.rerun()
                else:
                    st.markdown('<div class="log-line"><span>[ERROR]</span> Training CSV must contain at least an email column and a label column.</div>', unsafe_allow_html=True)
            except Exception as exc:
                st.markdown(
                    f'<div class="log-line"><span>[ERROR]</span> Failed to read training CSV: {html.escape(str(exc))}</div>',
                    unsafe_allow_html=True,
                )
        st.markdown('</div>', unsafe_allow_html=True)


if __name__ == '__main__':
    main()