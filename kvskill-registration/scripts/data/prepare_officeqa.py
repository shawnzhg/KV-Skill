"""Materializes OfficeQA into a train/validation/test split."""
import csv, html, json, os, re, sys
from pathlib import Path
from functools import lru_cache
from html.parser import HTMLParser


OQ = os.environ.get("OFFICEQA_RAW_DIR", str(
    Path(__file__).resolve().parents[2] / "data" / "officeqa_raw"))
CSVP = f"{OQ}/officeqa_full.csv"
JSONS = f"{OQ}/treasury_bulletins_parsed/jsons"

_ROOT = os.path.join(os.environ.get(
    "KVSKILL_REGISTRATION_ROOT", str(Path(__file__).resolve().parent.parent.parent)), "..")
MAN = f"{_ROOT}/SoftSkill/data/officeqa_id_split"
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "officeqa_split")
MAX_PAGE, MAX_TOTAL = 6000, 16000


class _T(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True); self.rows = []; self._r = None; self._c = None
    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t == "tr": self._r = []
        elif t in ("td", "th") and self._r is not None: self._c = []
    def handle_data(self, d):
        if self._c is not None: self._c.append(d)
    def handle_endtag(self, tag):
        t = tag.lower()
        if t in ("td", "th") and self._c is not None and self._r is not None:
            self._r.append(re.sub(r"\s+", " ", "".join(self._c)).strip()); self._c = None
        elif t == "tr" and self._r is not None:
            if any(self._r): self.rows.append(self._r)
            self._r = None; self._c = None


def _table_md(raw):
    p = _T()
    try: p.feed(raw)
    except Exception: p.rows = []
    rows = p.rows
    if not rows:
        return re.sub(r"\s+", " ", html.unescape(re.sub(r"(?is)<[^>]+>", " ", raw))).strip()
    w = max(len(r) for r in rows)
    rows = [r + [""] * (w - len(r)) for r in rows]
    esc = lambda c: str(c).replace("\n", " ").replace("|", "\\|").strip()
    lines = ["| " + " | ".join(esc(c) for c in rows[0]) + " |", "| " + " | ".join(["---"] * w) + " |"]
    lines += ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _render(content):
    t = content.strip()
    if not t: return ""
    if "<table" in t.lower(): return _table_md(t)
    t = html.unescape(t); t = re.sub(r"\r\n?", "\n", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


@lru_cache(maxsize=64)
def _elements(path):
    doc = json.load(open(path, encoding="utf-8")).get("document", {})
    return tuple(e for e in doc.get("elements", []) if isinstance(e, dict))


def render_page(stem, page):
    path = os.path.join(JSONS, stem + ".json")
    if not os.path.exists(path): return ""
    out = []
    for e in _elements(path):
        ids = {int(b.get("page_id")) for b in (e.get("bbox") or []) if isinstance(b, dict) and str(b.get("page_id", "x")).lstrip("-").isdigit()}
        if page not in ids: continue
        c = e.get("content")
        if isinstance(c, str) and c.strip():
            s = _render(c)
            if s: out.append(s)
    return "\n\n".join(out).strip()


def oracle_context(source_files, source_docs):
    files = [f.strip() for f in source_files.split("\n") if f.strip()]
    docs = [d.strip() for d in source_docs.split("\n") if d.strip()]
    blocks, total, seen = [], 0, set()
    for i, d in enumerate(docs):
        m = re.search(r"page=(\d+)", d)
        if not m: continue
        page = int(m.group(1))
        f = files[i] if i < len(files) else (files[0] if len(files) == 1 else None)
        if f is None: continue
        stem = os.path.splitext(f)[0]
        key = (stem, page)
        if key in seen: continue
        seen.add(key)
        txt = render_page(stem, page)[:MAX_PAGE]
        if not txt: continue
        block = f"[SOURCE: {stem}, page {page}]\n{txt}"
        if total + len(block) > MAX_TOTAL: break
        blocks.append(block); total += len(block)
    return "\n\n".join(blocks)


def main():
    rows = {r["uid"]: r for r in csv.DictReader(open(CSVP))}
    import string
    def norm(s):
        s = s.lower().strip().replace(",", "")
        s = "".join(ch for ch in s if ch not in string.punctuation or ch in "0123456789.-%")
        return " ".join(re.sub(r"\b(million|millions|billion|billions|dollars|dollar|nominal)\b", " ", s).split())
    for split in ("train", "val", "test"):
        man = json.load(open(os.path.join(MAN, split, "items.json")))
        out, have_ctx, ans_in_ctx = [], 0, 0
        for m in man:
            r = rows.get(m["uid"])
            if not r: continue
            ctx = oracle_context(r["source_files"], r["source_docs"])
            if ctx: have_ctx += 1
            if ctx and norm(r["answer"]) and norm(r["answer"]) in norm(ctx): ans_in_ctx += 1
            out.append({"id": m["uid"], "question": r["question"], "answers": [r["answer"]],
                        "context": ctx, "difficulty": r.get("difficulty", "")})
        d = os.path.join(OUT, split); os.makedirs(d, exist_ok=True)
        json.dump(out, open(os.path.join(d, "items.json"), "w"), ensure_ascii=False, indent=1)
        print(f"officeqa/{split}: {len(out)} items | with-context {have_ctx} | gold-answer-in-context {ans_in_ctx}")


if __name__ == "__main__":
    main()
