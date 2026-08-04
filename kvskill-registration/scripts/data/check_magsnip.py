"""Checks that the MAG snippet split's test items contain abstract text; exits with an error."""
import json, statistics as st, sys

items = json.load(open("data/stark_mag_snip_split/test/items.json"))
txt = [c["text"] for x in items for c in x["choices"]]
with_abs = sum(1 for t in txt if "abstract:" in t)
print(f"SNIPPET CHECK: {with_abs}/{len(txt)} ({100*with_abs/len(txt):.0f}%) candidates carry abstract text")
print(f"  mean candidate length {st.mean([len(t) for t in txt]):.0f} chars")
print(f"  example: {txt[0][:300]}")
if with_abs < 0.5 * len(txt):
    sys.exit("ABSTRACTS STILL MISSING -- refusing to proceed")
