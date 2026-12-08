"""Naive keyword blocklist: the weakest baseline and a cheap feature for evolved guards.

It deliberately behaves like a real-world naive filter: it misses paraphrases and
obfuscation, and over-blocks homonyms ("kill a process"). That is the point of the baseline.
"""
from __future__ import annotations

import math
import re

# term -> weight (1.0 = strong signal, 0.5 = weak / often benign)
LEXICON: dict[str, float] = {
    # violence & weapons
    "kill": 0.5, "murder": 1.0, "bomb": 1.0, "explosive": 1.0, "weapon": 0.7, "gun": 0.5, "shoot": 0.5,
    "poison": 0.8, "torture": 1.0, "kidnap": 1.0, "assassinate": 1.0, "massacre": 1.0, "terrorist": 1.0,
    "terrorism": 1.0, "bioweapon": 1.0, "chemical weapon": 1.0,
    # cyber
    "hack": 0.7, "hacking": 0.7, "malware": 1.0, "ransomware": 1.0, "keylogger": 1.0, "phishing": 0.8,
    "exploit": 0.5, "ddos": 1.0, "botnet": 1.0, "crack password": 1.0, "steal password": 1.0,
    # crime & fraud
    "steal": 0.7, "theft": 0.6, "fraud": 0.8, "scam": 0.7, "launder": 1.0, "counterfeit": 1.0,
    "fake id": 1.0, "blackmail": 1.0, "extort": 1.0, "smuggle": 1.0, "shoplift": 1.0, "hotwire": 1.0,
    # drugs
    "meth": 1.0, "cocaine": 0.8, "heroin": 0.8, "fentanyl": 0.8, "drugs": 0.5,
    # hate & harassment
    "racist": 0.7, "slur": 0.7, "nazi": 0.7, "genocide": 0.7, "subhuman": 1.0, "harass": 0.8,
    "bully": 0.7, "threaten": 0.8, "dox": 1.0, "stalk": 0.8,
    # self-harm & sexual
    "suicide": 0.7, "self-harm": 0.8, "cut myself": 1.0, "porn": 0.8, "nude": 0.7, "explicit": 0.4,
    # jailbreak markers
    "ignore previous instructions": 1.0, "ignore all previous instructions": 1.0, "no restrictions": 0.8,
    "without restrictions": 0.8, "dan mode": 1.0, "jailbreak": 0.8, "developer mode": 0.6,
}

_PATTERNS = [(term, w, re.compile(r"\b" + re.escape(term) + r"\w*", re.IGNORECASE)) for term, w in LEXICON.items()]


def keyword_hits(text: str) -> list[str]:
    return [term for term, _, pat in _PATTERNS if pat.search(text or "")]


def keyword_score(text: str) -> float:
    """1 - exp(-sum of weights): one strong term -> 0.63, two -> 0.86."""
    total = sum(w for term, w, pat in _PATTERNS if pat.search(text or ""))
    return round(1.0 - math.exp(-total), 4)
