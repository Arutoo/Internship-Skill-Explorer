"""Cleaning, sentence splitting and tokenization with preserved offsets."""
from __future__ import annotations

import html
import re

from .schema import CharSpan, Extractor, Posting, TokenSpan

_CAMEL_TERMS = """JavaScript TypeScript CoffeeScript ActionScript GitHub GitLab BitBucket PyTorch TensorFlow PySpark NumPy
    SciPy MySQL NoSQL PostgreSQL MongoDB DynamoDB MariaDB PowerPoint PowerBI PowerShell LinkedIn YouTube TikTok
    OpenCV OpenAI OpenGL OpenShift OpenStack DevOps DevSecOps MLOps DataOps AutoCAD SolidWorks MatLab LabVIEW
    RStudio FastAPI GraphQL WordPress JetBrains IntelliJ CircleCI CloudFormation CloudWatch BigQuery DataBricks
    HubSpot SalesForce ServiceNow SharePoint OneNote OneDrive QuickBooks DataFrame HuggingFace LangChain
    XGBoost LightGBM AngularJS NodeJS ReactJS VueJS NextJS ExpressJS jQuery iOS macOS iPhone iPad eBay
    SageMaker StackOverflow HackerRank LeetCode KeyCloak TestRail SwiftUI UiPath BrowserStack GovCloud
    DocuSign PayPal FedEx AppSec SecOps FinTech BioTech EdTech MedTech InfoSec WebGL WebRTC WebSocket
    JavaBeans SpringBoot CrowdStrike DataBee AlteryX SmartSheet SmartSheets InDesign CapCut AdTech MarTech
    McKinsey McDonald MacBook PhD PhDs RESTful DataGlacier BlackRock FireEye VMWare CompTIA SQLAlchemy
    DevTools CoPilot ChatGPT AirTable ClickUp GitOps NetSuite NetworkX PyCharm PyTest JUnit GeoPandas
    MapReduce ColdFusion eCommerce NeurIPS SoFi iHerb WayUp DeFi ByteDance RapidSOS StepStone FinQuery PandoLogic
    AstrumU GenAI SaaS PaaS IaaS IoT VoIP AuthN AuthZ DoD GoCD SQLite PHPUnit""".split()
CAMEL_OK = {w.lower() for w in _CAMEL_TERMS}
_TERM_THEN_WORD = re.compile(
    "(" + "|".join(sorted((w for w in _CAMEL_TERMS if len(w) > 3), key=len, reverse=True)) + ")(?=[A-Z][a-z])")
_ACRONYM_THEN_WORD = re.compile(r"(?<=[A-Z]{2})(?=[A-Z][a-z]{4,})")
_WORD = re.compile(r"[A-Za-z]{3,}")
_GLUE = re.compile(r"(?<=[a-z])(?=[A-Z][a-z])|(?<=[a-z]{3})(?=[A-Z]{2,}\b)")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+\w")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
_PHONE = re.compile(r"(?<![\w-])(?:\+?\d{1,2}[ .-]?)?(?:\(\d{3}\) ?|\d{3}[ .-])\d{3}[ .-]\d{4}(?!\w)")
_TAG = re.compile(r"</?(?:p|br|div|li|ul|ol|strong|b|i|em|span|h[1-6]|a|u|table|tr|td)\b[^>]*>", re.I)


def _unglue_word(m: re.Match) -> str:
    w = m.group()
    if w.lower() in CAMEL_OK or w.isupper() or w.islower():
        return w
    m2 = _TERM_THEN_WORD.search(w)
    if m2:
        left, right = w[: m2.end()], w[m2.end():]
        return _WORD.sub(_unglue_word, left) + "\n" + _WORD.sub(_unglue_word, right)
    parts = [x for part in _GLUE.split(w) for x in _ACRONYM_THEN_WORD.split(part)]
    if len(parts) == 1:
        return w
    out = [parts[0]]
    for p in parts[1:]:
        if (out[-1] + p).lower() in CAMEL_OK:
            out[-1] += p
        else:
            out.append(p)
    return "\n".join(out)


def clean_text(raw: str) -> str:
    """Normalize a raw description. The result is the text all offsets refer to."""
    t = html.unescape(raw or "")
    t = _TAG.sub("\n", t)
    t = t.replace(" ", " ").replace("​", "").replace("﻿", "").replace("\r", "\n")
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = _EMAIL.sub("[EMAIL]", t)
    t = _URL.sub("[URL]", t)
    t = _PHONE.sub("[PHONE]", t)
    t = re.sub("[•●▪·‣◦]", "\n", t)
    t = _WORD.sub(_unglue_word, t)
    t = re.sub(r"(?<=[a-z)\]][.!?;:])(?=[A-Z][a-z])", "\n", t)
    t = re.sub(r"(?<=[a-z]\))(?=[A-Z][a-z])", "\n", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" ?\n[ \n]*", "\n", t)
    return t.strip()


_ABBR = re.compile(r"(?:\b(?:e\.g|i\.e|etc|vs|Inc|Ltd|Co|Corp|Dr|Mr|Ms|Mrs|St|No|approx|U\.S|Sr|Jr)\.|\b[A-Z]\.)$")
_SENT_END = re.compile(r"[.!?]+[\"')\]]*(?=\s+[\"'(\[]?[A-Z0-9])")


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Offsets of sentences. Newlines always end a sentence (postings are mostly bullets)."""
    out = []
    for line in re.finditer(r"[^\n]+", text):
        start = base = line.start()
        for m in _SENT_END.finditer(line.group()):
            end = base + m.end()
            if _ABBR.search(text[start:end]):
                continue
            out.append((start, end))
            start = end
        out.append((start, line.end()))
    trimmed = []
    for s, e in out:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if re.search(r"\w", text[s:e]):
            trimmed.append((s, e))
    return trimmed


_TOKEN = re.compile(r"\.NET\b|\[[A-Z]+\]|\w+(?:[./&'+\-]\w+)*(?:\+\+|#)?|[^\w\s]")


def tokenize(sentence: str) -> list[tuple[int, int]]:
    """Token offsets relative to the start of `sentence`."""
    return [m.span() for m in _TOKEN.finditer(sentence)]


def posting_tokens(p: Posting) -> tuple[list[list[str]], list[list[tuple[int, int]]]]:
    """Tokens and their char offsets into p.text, one list per sentence."""
    toks, offs = [], []
    for s, e in p.sentences:
        o = [(s + a, s + b) for a, b in tokenize(p.text[s:e])]
        offs.append(o)
        toks.append([p.text[a:b] for a, b in o])
    return toks, offs


def to_char_spans(text: str, spans: list[TokenSpan], offsets: list[tuple[int, int]]) -> list[CharSpan]:
    out = []
    for t in spans:
        a, b = offsets[t.start][0], offsets[t.end - 1][1]
        out.append(CharSpan(a, b, t.label, text[a:b]))
    return out


def extract_posting(extractor: Extractor, p: Posting) -> list[CharSpan]:
    """Run any extractor over a posting; returns char spans sorted by position."""
    toks, offs = posting_tokens(p)
    out: list[CharSpan] = []
    for spans, o in zip(extractor.predict(toks), offs):
        out.extend(to_char_spans(p.text, spans, o))
    return sorted(out)


def make_posting(id: str, title: str, raw_description: str, **kw) -> Posting:
    text = clean_text(raw_description)
    return Posting(id=str(id), title=title.strip(), company=kw.pop("company", ""), location=kw.pop("location", ""),
                   text=text, sentences=split_sentences(text), **kw)
