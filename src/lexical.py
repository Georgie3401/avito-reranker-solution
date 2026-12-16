"""Russian product matching, with one offline record per query/title pair."""
import argparse
from functools import lru_cache
import re

import numpy as np
import pandas as pd
import pymorphy3
from rapidfuzz import fuzz

from src.checkpoint import WORK, check_space, save_frame


ALIASES = {
    "пс": "ps", "playstation": "ps", "плейстейшен": "ps", "плейстейшн": "ps",
    "айфон": "iphone", "айфона": "iphone", "эппл": "apple", "макс": "max", "про": "pro",
    "самсунг": "samsung", "сяоми": "xiaomi", "редми": "redmi", "иксбокс": "xbox",
    "комп": "компьютер", "пк": "компьютер", "видеоадаптер": "видеокарта",
    "гб": "gb", "тб": "tb", "ггц": "ghz", "мм": "mm", "см": "cm", "кг": "kg",
    "р": "r", "х": "x", "ориг": "оригинал", "зима": "зимний", "лето": "летний",
}
STOP = set("и в из с со для под по на от у купить или продажа э".split())
ACCESSORIES = set("чехол кабель плёнка стекло зарядка запчасть коробка ремешок держатель "
                  "адаптер аксессуар аккумулятор запчасти пульт деталь".split())
TOKEN = re.compile(r"[а-яёa-z]+|\d+(?:[.,]\d+)?")
ROMAN = str.maketrans(dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
                              "a b v g d e e zh z i y k l m n o p r s t u f h ts ch sh shch _ y _ e yu ya".split())))
KEYBOARD = str.maketrans("qwertyuiopasdfghjklzxcvbnm", "йцукенгшщзфывапролдячсмить")


@lru_cache(maxsize=1)
def morphology():
    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=250000)
def lemma(word):
    if word in ALIASES:
        return ALIASES[word]
    if len(word) >= 3 and "а" <= word[0] <= "я":
        word = morphology().parse(word)[0].normal_form
    return ALIASES.get(word, word)


@lru_cache(maxsize=40000)
def clean(text):
    words = TOKEN.findall(text.lower().replace("ё", "е").replace("[скрыто]", ""))
    filtered = [lemma(w.replace(",", ".")) for w in words if w not in STOP]
    unique = set(filtered)
    nums = {s for s in unique if s[0].isdigit()}
    return filtered, unique, nums, " ".join(filtered)


def compare(query, title):
    q, qw, qn, qs = clean(query)
    t, tw, tn, ts = clean(title)
    common = qw & tw
    n = max(1, len(qw))
    k = max(1, len(tw))
    match = len(common)
    fuzzy = sum(max((fuzz.ratio(w, v) for v in tw), default=0) for w in qw-common)
    numeric = len(qn & tn)
    return (
        match/n, match/k, match/max(1, len(qw | tw)), (match+0.01*fuzzy)/n,
        bool(q and t) and q[0] == t[0], bool(q) and q[0] in tw,
        bool(q) and qs in ts, len(qw-tw), len(tw-qw),
        fuzz.ratio(qs, ts), fuzz.partial_ratio(qs, ts), fuzz.token_sort_ratio(qs, ts),
        fuzz.token_set_ratio(qs.translate(ROMAN), ts.translate(ROMAN)),
        fuzz.ratio(qs.translate(KEYBOARD), ts),
        numeric/len(qn) if qn else np.nan, len(tn-qn), bool(qn and tn and not numeric),
        bool(tw & ACCESSORIES and not qw & ACCESSORIES), "для" in title.lower().split(),
        "новый" in tw, "оригинал" in tw, "бу" in tw, "торг" in tw,
        "!" in title, sum(c.isupper() for c in title)/max(1, len(title)),
        sum(c.isdigit() for c in title)/max(1, len(title)),
    )


NAMES = ("lemma_recall lemma_precision lemma_jaccard fuzzy_recall first_same first_present "
         "lemma_phrase missing_words extra_words fuzzy_ratio fuzzy_partial fuzzy_sorted "
         "roman_set keyboard numeric_recall extra_numbers numeric_conflict accessory "
         "for_product new_item original used negotiable exclamation uppercase digit_fraction").split()


def build(split):
    mapping = pd.read_parquet(WORK/f"{split}_map.parquet")
    pairs = pd.read_parquet(WORK/"pairs.parquet")
    end = int(mapping.pair.max())+1
    blocks = []
    for start in range(0, end, 32768):
        check_space()
        path = WORK/"lexical"/f"{start:07}.parquet"
        if not path.exists():
            part = pairs.iloc[start:start+32768]
            rows = np.empty((len(part), len(NAMES)), dtype=np.float32)
            for i, (q, t) in enumerate(zip(part["query"], part.title)):
                rows[i] = compare(q, t)
            save_frame(pd.DataFrame(rows, columns=NAMES), path)
            print("lexical", start+len(part), "/", len(pairs))
        blocks.append(pd.read_parquet(path))
    result = pd.concat(blocks, ignore_index=True).iloc[mapping.pair].reset_index(drop=True)
    for c in ["lemma_recall", "lemma_precision", "fuzzy_recall", "fuzzy_ratio", "roman_set"]:
        grouped = result[c].groupby(mapping.search_id, sort=False)
        result[c+"_gap"] = grouped.transform("max")-result[c]
        result[c+"_pct"] = grouped.rank(pct=True).astype("float32")
    save_frame(pd.concat([mapping.drop(columns="pair"), result], axis=1),
               WORK/f"{split}_lexical.parquet")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["train", "test"])
    build(p.parse_args().split)
