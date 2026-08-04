"""Materializes STaRK as multiple-choice tasks with a schema skill document."""
from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import os
import pickle
import random
import re
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
HF = "https://huggingface.co/datasets/snap-stanford/stark/resolve/main"
CHOICE_LABELS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]

QA_FILES = ["qa/{ds}/stark_qa/stark_qa.csv", "qa/{ds}/split/train.index",
            "qa/{ds}/split/val.index", "qa/{ds}/split/test.index"]
SKB_ZIP = "skb/{ds}/processed.zip"


def fetch(ds: str, raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for tmpl in QA_FILES:
        rel = tmpl.format(ds=ds)
        dest = raw_dir / os.path.basename(rel)
        if not dest.exists():
            print(f"  downloading {rel}", flush=True)
            urllib.request.urlretrieve(f"{HF}/{rel}", dest)
    zpath = raw_dir / "processed.zip"
    if not zpath.exists():
        rel = SKB_ZIP.format(ds=ds)
        print(f"  downloading {rel} (this is the big one)", flush=True)
        urllib.request.urlretrieve(f"{HF}/{rel}", zpath)
    if not (raw_dir / "processed").exists():
        print("  unzipping processed SKB", flush=True)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(raw_dir)


def load_skb(raw_dir: Path) -> dict:
    p = raw_dir / "processed"
    return {
        "node_type_dict": pickle.load(open(p / "node_type_dict.pkl", "rb")),
        "edge_type_dict": pickle.load(open(p / "edge_type_dict.pkl", "rb")),
        "node_info": pickle.load(open(p / "node_info.pkl", "rb")),
        "node_types": torch.load(p / "node_types.pt", weights_only=False).numpy(),
        "edge_types": torch.load(p / "edge_types.pt", weights_only=False).numpy(),
        "edge_index": torch.load(p / "edge_index.pt", weights_only=False).numpy(),
    }


def load_queries(raw_dir: Path) -> tuple[dict, dict]:
    rows = {}
    with open(raw_dir / "stark_qa.csv") as f:
        for r in csv.DictReader(f):
            rows[str(r["id"])] = {"query": r["query"],
                                  "answer_ids": ast.literal_eval(r["answer_ids"])}
    splits = {}
    for s in ("train", "val", "test"):
        splits[s] = [t.strip() for t in (raw_dir / f"{s}.index").read_text().split() if t.strip()]
    return rows, splits


_SKIP_DETAIL_KEYS = {"query", "_id", "_score", "genomic_pos", "genomic_pos_hg19", "alias",
                     "entrezgene", "taxid", "type_of_gene"}


_NAME_KEYS = ("name", "DisplayName", "title", "OriginalTitle")

_PRIORITY_KEYS = ("abstract", "summary", "description", "definition", "details", "title")
_METADATA_KEYS = {"DocType", "BookTitle", "Year", "Date", "Publisher", "JournalId",
                  "ConferenceSeriesId", "ConferenceInstanceId", "ConferenceSeriesId.1",
                  "OriginalVenue", "JournalDisplayName", "JournalRank", "JournalPaperCount",
                  "JournalCitationCount", "ConferenceSeriesRank", "ConferenceSeriesDisplayName",
                  "ConferenceSeriesPaperCount", "ConferenceSeriesCitationCount",
                  "ConferenceInstancesDisplayName", "ConferenceInstancesPaperCount",
                  "ConferenceInstanceCitationCount", "Location", "StartDate", "EndDate",
                  "PaperRank", "Rank", "PaperCount", "CitationCount", "EstimatedCitationCount",
                  "ReferenceCount", "PaperCitationCount", "Level", "OriginalTitle",
                  "LastKnownAffiliationId"}

_SKIP_NODE_KEYS = {"id", "new_id", "mag_id", "type", "name", "DisplayName", "details"}


def _flatten_detail(value, budget: int) -> str:
    if isinstance(value, str):
        return value[:budget]
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        parts = [_flatten_detail(v, budget) for v in value[:4]]
        return "; ".join(p for p in parts if p)[:budget]
    if isinstance(value, dict):
        parts = []
        for k, v in value.items():
            if k in _SKIP_DETAIL_KEYS:
                continue
            s = _flatten_detail(v, budget // 2)
            if s:
                parts.append(f"{k}: {s}")
            if sum(len(p) for p in parts) > budget:
                break
        return "; ".join(parts)[:budget]
    return ""


def _node_payload(info: dict) -> dict:
    if isinstance(info.get("details"), (dict, list)):
        return info["details"]
    out = {}
    for k in _PRIORITY_KEYS:
        v = info.get(k)
        if isinstance(v, str) and v.strip() and v.strip() != "-1":
            out[k] = v
    for k, v in info.items():
        if k in _SKIP_NODE_KEYS or k in _METADATA_KEYS or k in out:
            continue
        if isinstance(v, str) and v.strip() and v.strip() != "-1":
            out[k] = v
    return out


def node_doc(skb: dict, idx: int, detail_chars: int = 600) -> str:
    info = skb["node_info"][idx]
    ntype = skb["node_type_dict"][int(skb["node_types"][idx])]
    det = _flatten_detail(_node_payload(info), detail_chars)
    return f"{node_name(skb, idx)} ({ntype}). {det}".strip()


def node_name(skb: dict, idx: int) -> str:
    info = skb["node_info"][idx]
    for k in _NAME_KEYS:
        v = info.get(k)
        if isinstance(v, str) and v.strip() and v.strip() != "-1":
            return v.strip()
    return f"node_{idx}"


def node_type(skb: dict, idx: int) -> str:
    return skb["node_type_dict"][int(skb["node_types"][idx])]


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP = set(("the a an of and or in on for to with by is are was were be been it its this that "
             "what which who whom whose how why when where can could would should do does did "
             "any some all as at from into about not no such other than then there these those").split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP and len(t) > 1]


class BM25:

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n_docs = len(docs)
        self.doc_len = np.zeros(self.n_docs, dtype=np.float32)
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            toks = tokenize(d)
            self.doc_len[i] = len(toks)
            for term, tf in Counter(toks).items():
                postings[term].append((i, tf))
            if (i + 1) % 20000 == 0:
                print(f"    indexed {i + 1}/{self.n_docs}", flush=True)
        self.avgdl = float(self.doc_len.mean()) or 1.0
        self.postings, self.idf = {}, {}
        for term, plist in postings.items():
            ids = np.fromiter((p[0] for p in plist), dtype=np.int32, count=len(plist))
            tfs = np.fromiter((p[1] for p in plist), dtype=np.float32, count=len(plist))
            self.postings[term] = (ids, tfs)
            df = len(plist)
            self.idf[term] = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def top_k(self, query: str, k: int, exclude: set[int] | None = None) -> list[int]:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for term in set(tokenize(query)):
            post = self.postings.get(term)
            if post is None:
                continue
            ids, tfs = post
            denom = tfs + self.k1 * (1 - self.b + self.b * self.doc_len[ids] / self.avgdl)
            scores[ids] += self.idf[term] * (tfs * (self.k1 + 1)) / denom
        if exclude:
            scores[np.fromiter(exclude, dtype=np.int64, count=len(exclude))] = -1.0
        n = min(k, self.n_docs)
        part = np.argpartition(-scores, n - 1)[:n]
        return [int(i) for i in part[np.argsort(-scores[part])] if scores[i] > 0]


def build_schema_skill(skb: dict, ds: str, max_pairs_per_rel: int = 4,
                       examples_per_type: int = 3, show_counts: bool = True) -> str:
    ntd, etd = skb["node_type_dict"], skb["edge_type_dict"]
    ntypes, etypes, ei = skb["node_types"], skb["edge_types"], skb["edge_index"]

    counts = Counter(int(t) for t in ntypes)
    examples: dict[int, list[str]] = defaultdict(list)
    for idx in range(len(ntypes)):
        t = int(ntypes[idx])
        if len(examples[t]) < examples_per_type:
            examples[t].append(node_name(skb, idx))
        if all(len(examples[k]) >= examples_per_type for k in counts):
            break

    head_t, tail_t = ntypes[ei[0]], ntypes[ei[1]]
    key = (head_t.astype(np.int64) * 1000 + etypes.astype(np.int64)) * 1000 + tail_t.astype(np.int64)
    uniq, cnt = np.unique(key, return_counts=True)
    by_rel: dict[int, list[tuple[str, str, int]]] = defaultdict(list)
    for k, c in zip(uniq.tolist(), cnt.tolist()):
        h, rest = divmod(k, 1_000_000)
        r, t = divmod(rest, 1000)
        by_rel[r].append((ntd[h], ntd[t], c))

    lines = [f"# Schema of the STaRK-{ds} knowledge graph", ""]
    lines.append(f"Entities: {len(ntypes):,}. Relations: {len(etypes):,}. "
                 f"{len(ntd)} entity types, {len(etd)} relation types.")
    lines.append("")
    lines.append("## Entity types")
    for t in sorted(counts, key=lambda x: -counts[x]):
        line = f"- {ntd[t]}"
        if show_counts:
            line += f" ({counts[t]:,})"
        if examples_per_type:
            line += " e.g. " + ", ".join(examples[t][:examples_per_type])
        lines.append(line)
    lines.append("")
    lines.append("## Relation types (head -> tail)")
    for r in sorted(by_rel, key=lambda x: etd[x]):
        pairs = sorted(by_rel[r], key=lambda p: -p[2])[:max_pairs_per_rel]
        lines.append(f"- {etd[r]}: " + "; ".join(f"{h}->{t}" for h, t, _ in pairs))
    lines.append("")
    lines.append("## How to use this schema")
    lines.append("- Decide which entity type the question asks for; the answer is always an entity "
                 "of exactly one type. Reject candidates of any other type.")
    lines.append("- Decompose the question into the relations above; each constraint is one edge. "
                 "A candidate must satisfy every constraint, not just the most salient one.")
    lines.append("- Every relation is stored in both directions; the pair shown is the more "
                 "frequent orientation, so read it as an undirected link between those two types.")
    return "\n".join(lines) + "\n"


def count_tokens(text: str, hub: str) -> int | None:
    try:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import AutoTokenizer
        return len(AutoTokenizer.from_pretrained(hub)(text)["input_ids"])
    except Exception as e:
        print(f"  [warn] token count unavailable ({type(e).__name__}); using char/4 estimate")
        return None


def full_skill(skb: dict, ds: str, hub: str, max_pairs: int, examples: int) -> tuple[str, int]:
    text = build_schema_skill(skb, ds, max_pairs_per_rel=max_pairs, examples_per_type=examples)
    n = count_tokens(text, hub)
    return text, (n if n is not None else len(text) // 4)


def make_choices(texts: list[str], gold_text: str, rng: random.Random) -> dict:
    opts = [gold_text] + [t for t in texts if t != gold_text]
    opts = opts[: len(CHOICE_LABELS)]
    rng.shuffle(opts)
    choices = [{"label": CHOICE_LABELS[i], "text": t} for i, t in enumerate(opts)]
    gold = next(c for c in choices if c["text"] == gold_text)
    return {"choices": choices, "correct_choice": {"label": gold["label"], "text": gold["text"]}}


def candidate_text(skb: dict, idx: int, show_type: bool, snippet_chars: int) -> str:
    t = f"{node_name(skb, idx)} ({node_type(skb, idx)})" if show_type else node_name(skb, idx)
    if snippet_chars:
        tail = node_doc(skb, idx, detail_chars=snippet_chars).split(").", 1)[-1].strip()[:snippet_chars]
        if tail:
            t = f"{t} - {tail}"
    return t


def build_rerank_items(skb: dict, bm25: BM25, queries: dict, ids: list[str], args,
                       rng: random.Random) -> list[dict]:
    items, skipped = [], 0
    pool = max(args.n_choices * 8, 60)
    n_nodes = len(skb["node_types"])
    for n_done, qid in enumerate(ids):
        q = queries[qid]
        golds = [a for a in q["answer_ids"] if 0 <= a < n_nodes]
        if not golds:
            skipped += 1
            continue
        gold = rng.choice(golds)
        if node_name(skb, gold).startswith("node_"):
            skipped += 1
            continue
        gtype = node_type(skb, gold)
        gold_text = candidate_text(skb, gold, args.show_type, args.snippet_chars)

        cands = [c for c in bm25.top_k(q["query"], pool, exclude=set(golds))
                 if not node_name(skb, c).startswith("node_")]
        same = [c for c in cands if node_type(skb, c) == gtype]
        diff = [c for c in cands if node_type(skb, c) != gtype]
        n_dist = args.n_choices - 1
        n_wrong_type = int(round(n_dist * args.wrong_type_frac))
        picked = diff[:n_wrong_type] + same[: n_dist - n_wrong_type]
        if len(picked) < n_dist:
            seen = set(picked)
            picked += [c for c in cands if c not in seen][: n_dist - len(picked)]
        texts = [candidate_text(skb, c, args.show_type, args.snippet_chars) for c in picked]
        texts = [t for t in dict.fromkeys(texts) if t != gold_text]
        if len(texts) < n_dist:
            skipped += 1
            continue

        items.append({"id": f"stark-{qid}", "question": q["query"],
                      **make_choices(texts, gold_text, rng),
                      "gold_node_id": gold, "gold_node_type": gtype,
                      "all_answer_ids": q["answer_ids"]})
        if (n_done + 1) % 500 == 0:
            print(f"    built {len(items)} items ({n_done + 1}/{len(ids)} queries)", flush=True)
    if skipped:
        print(f"    skipped {skipped} queries (no usable candidate pool)")
    return items


def build_type_items(skb: dict, queries: dict, ids: list[str], rng: random.Random) -> list[dict]:
    all_types = sorted(set(skb["node_type_dict"].values()))
    n_nodes = len(skb["node_types"])
    items, skipped = [], 0
    for qid in ids:
        q = queries[qid]
        types = {node_type(skb, a) for a in q["answer_ids"] if 0 <= a < n_nodes}
        if len(types) != 1:
            skipped += 1
            continue
        gold_type = types.pop()
        distract = [t for t in all_types if t != gold_type]
        if len(all_types) > len(CHOICE_LABELS):
            distract = rng.sample(distract, len(CHOICE_LABELS) - 1)
        items.append({"id": f"stark-{qid}", "question": q["query"],
                      **make_choices(distract, gold_type, rng),
                      "all_answer_ids": q["answer_ids"]})
    if skipped:
        print(f"    skipped {skipped} queries (answers span multiple entity types)")
    distinct = {it["correct_choice"]["text"] for it in items}
    if len(distinct) < 2:
        raise SystemExit(
            f"mode=type is DEGENERATE for this dataset: every answer has type {distinct}. "
            f"The task would be a constant. Build only --mode rerank here.")
    return items


def inspect(skb: dict, queries: dict, sample: int = 3000, detail_chars: int = 400) -> None:
    nt = skb["node_types"]
    first: dict[int, int] = {}
    for i in range(len(nt)):
        t = int(nt[i])
        first.setdefault(t, i)
        if len(first) == len(skb["node_type_dict"]):
            break
    print("  --- one node per type ---")
    for t, i in sorted(first.items()):
        print(f"    [{skb['node_type_dict'][t]}] name={node_name(skb, i)!r}")
        print(f"        doc={node_doc(skb, i, detail_chars)[:200]!r}")
    rng = random.Random(0)
    samp = [rng.randrange(len(nt)) for _ in range(sample)]
    nameless = sum(node_name(skb, i).startswith("node_") for i in samp)
    thin = sum(len(node_doc(skb, i, detail_chars)) < 25 for i in samp)
    print(f"  --- of {sample} sampled nodes: {nameless} ({100*nameless/sample:.1f}%) nameless, "
          f"{thin} ({100*thin/sample:.1f}%) with <25-char docs ---")

    if nameless > sample * 0.5:
        print("  ** ERROR: most nodes have no readable label -- _NAME_KEYS does not match this "
              "SKB's record layout. Splits built now would be garbage. **")
    elif nameless:
        print(f"  (nameless nodes are excluded from golds and distractors at item-build time)")
    if thin > sample * 0.5:
        print("  note: most documents are name-only. Fine if this SKB's entities have no text "
              "attributes; otherwise check _node_payload against the record keys printed above.")
    counts = Counter()
    for q in list(queries.values())[:3000]:
        for a in q["answer_ids"]:
            if 0 <= a < len(nt):
                counts[node_type(skb, a)] += 1
    print(f"  --- answer node types (first 3000 queries): {counts.most_common()} ---", flush=True)


def write_split(out_dir: Path, split: str, items: list[dict]) -> None:
    d = out_dir / split
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "items.json", "w") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="prime", choices=["prime", "mag", "amazon"])
    ap.add_argument("--mode", default="both", choices=["rerank", "type", "both", "skill"])
    ap.add_argument("--n_choices", type=int, default=10, help="candidates per rerank item (<=10)")
    ap.add_argument("--wrong_type_frac", type=float, default=0.5,
                    help="fraction of distractors forced to a node type other than the gold's; "
                         "1.0 makes the task purely type-discrimination (schema-solvable), "
                         "0.0 makes it purely entity knowledge")
    ap.add_argument("--show_type", type=int, default=1, help="print each candidate's entity type")
    ap.add_argument("--detail_chars", type=int, default=600,
                    help="chars of each node's `details` payload fed to the BM25 index. Lower it "
                         "for large SKBs (MAG has ~1.87M nodes) to cut index memory.")
    ap.add_argument("--snippet_chars", type=int, default=0,
                    help="chars of node description per candidate (0 = names+types only)")
    ap.add_argument("--max_train", type=int, default=2000)
    ap.add_argument("--max_val", type=int, default=300)
    ap.add_argument("--max_test", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_pairs", type=int, default=4,
                    help="max (head,tail) type pairs listed per relation type")
    ap.add_argument("--examples", type=int, default=3, help="example entities listed per type")
    ap.add_argument("--hub", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--inspect", action="store_true",
                    help="print per-node-type name/document samples and the answer-type "
                         "distribution, then continue. Run this for any NEW dataset.")
    ap.add_argument("--suffix", default="",
                    help="suffix for the output split dirs, e.g. _snip -> data/stark_prime_snip_split. "
                         "Lets a variant (different --snippet_chars) coexist with the base splits.")
    ap.add_argument("--raw_dir", default="")
    ap.add_argument("--out_root", default="")
    args = ap.parse_args()
    if args.n_choices > len(CHOICE_LABELS):
        sys.exit(f"--n_choices must be <= {len(CHOICE_LABELS)}")

    ds = args.dataset
    out_root = Path(args.out_root) if args.out_root else ROOT / "data"
    raw_dir = Path(args.raw_dir) if args.raw_dir else out_root / "stark_raw" / ds

    print(f"[1/5] fetching STaRK-{ds} into {raw_dir}")
    fetch(ds, raw_dir)

    print("[2/5] loading SKB")
    skb = load_skb(raw_dir)
    queries, splits = load_queries(raw_dir)
    print(f"  {len(skb['node_types']):,} nodes, {len(skb['edge_types']):,} edges, "
          f"{len(queries):,} queries "
          f"({', '.join(f'{s}={len(v)}' for s, v in splits.items())})")

    if args.inspect:
        print("[2b/5] inspecting SKB accessors")
        inspect(skb, queries, detail_chars=args.detail_chars)

    print("[3/5] building the schema skill document")
    skill_text, n_tok = full_skill(skb, ds, args.hub, args.max_pairs, args.examples)
    skill_dir = out_root / "skills"
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_path = skill_dir / f"stark_{ds}_skill.md"
    skill_path.write_text(skill_text)
    print(f"  wrote {skill_path} ({len(skill_text)} chars, {n_tok} tokens)")
    if n_tok > 512:
        print(f"  -> MUST derive with --slots {1 << (n_tok - 1).bit_length()} (>= {n_tok}): the "
              f"512 default would TRUNCATE this schema, giving the KV condition a different "
              f"skill than the text condition.")
    else:
        print(f"  -> fits the 512-slot default; use whatever --slots the rest of the run uses "
              f"(slots only cap N, they do not pad).")
    if args.mode == "skill":
        return

    rng = random.Random(args.seed)
    caps = {"train": args.max_train, "val": args.max_val, "test": args.max_test}
    sel = {s: (rng.sample(v, caps[s]) if caps[s] and caps[s] < len(v) else list(v))
           for s, v in splits.items()}

    if args.mode in ("type", "both"):
        print("[4/5] building mode=type splits")
        out = out_root / f"stark_{ds}{args.suffix}_type_split"
        for s in ("train", "val", "test"):
            items = build_type_items(skb, queries, sel[s], random.Random(args.seed))
            write_split(out, s, items)
            print(f"  {s}: {len(items)} items -> {out / s / 'items.json'}")
    else:
        print("[4/5] mode=type skipped")

    if args.mode in ("rerank", "both"):
        print("[5/5] building mode=rerank splits (BM25 index over all node documents)")
        n_nodes = len(skb["node_types"])
        docs = [node_doc(skb, i, detail_chars=args.detail_chars) for i in range(n_nodes)]
        print(f"  corpus: {n_nodes:,} docs, {sum(map(len, docs)) / 1e6:.0f} MB of text "
              f"(detail_chars={args.detail_chars})", flush=True)
        bm25 = BM25(docs)
        out = out_root / f"stark_{ds}{args.suffix}_split"
        for s in ("train", "val", "test"):
            items = build_rerank_items(skb, bm25, queries, sel[s], args, random.Random(args.seed))
            write_split(out, s, items)
            print(f"  {s}: {len(items)} items -> {out / s / 'items.json'}")
    else:
        print("[5/5] mode=rerank skipped")

    print("DONE")


if __name__ == "__main__":
    main()
