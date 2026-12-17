"""Second decoding pass for short, ambiguous weather status announcements."""

import re
from scipy.signal import resample_poly
from rapidfuzz.distance import Levenshtein

ALERT = re.compile(r"\b(?:warning|watch|advisory)\b", re.I)
NEGATIVE = re.compile(r"\b(?:never|not|no|without)\b|n['’]t\b", re.I)
CANCEL = re.compile(r"\bcancell?ed\b", re.I)
ACTIVE = re.compile(r"\b(?:remains?|is|still|now)\s+in effect\b", re.I)


def words(s):
    return " ".join(re.findall(r"[\w'’]+", s.lower().replace("cancelled", "canceled")))


def unclear(s):
    s = words(s)
    return bool(
        ALERT.search(s)
        and not NEGATIVE.search(s)
        and not CANCEL.search(s)
        and not ACTIVE.search(s)
        and re.search(r"\b(?:uncancel\w*|remains?|has been|was|is)\b", s)
    )


def choose(original, votes):
    if not unclear(original) or any(NEGATIVE.search(t) for t in votes):
        return original
    for pattern, opposite in [(CANCEL, ACTIVE), (ACTIVE, CANCEL)]:
        agreeing = [t for t in votes if pattern.search(words(t)) and ALERT.search(t)]
        if len(agreeing) < 3 or any(opposite.search(words(t)) for t in votes):
            continue
        # Keep the hazard and preceding words stable. Never synthesize status words.
        complete = [
            t
            for t in agreeing
            if re.search(r"\b(?:has been|is|was) canceled\b", words(t))
        ]
        candidate = min(
            complete or agreeing,
            key=lambda t: sum(
                Levenshtein.distance(words(t).split(), words(v).split())
                for v in agreeing
            ),
        )
        if words(original).split()[:4] == words(candidate).split()[:4]:
            return candidate
    return original


def second_pass(model, x, first, decoder, adapter):
    if len(x) > 256000 or not unclear(first):
        return first
    prior = model.decoder.ln
    try:
        model.decoder.ln = adapter
        votes = decoder(
            model, [x] + [resample_poly(x, n, 100) for n in (90, 95, 105, 110)]
        )
    finally:
        model.decoder.ln = prior
    return choose(first, votes)
