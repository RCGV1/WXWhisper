"""Contextual formatting and location spelling for weather broadcasts."""

import gzip, json, re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import jellyfish
from rapidfuzz.fuzz import ratio
import numpy as np


def key(s):
    return re.sub("[^a-z]", "", s.lower())


@lru_cache(maxsize=1)
def gazetteer(path):
    with gzip.open(path, "rt") as f:
        rows = [r for r in json.load(f) if not r[-1]]
    idx = defaultdict(list)
    for i, r in enumerate(rows):
        idx[key(r[0])].append(i)
    return rows, idx, np.array([[r[1], r[2]] for r in rows])


def nearby(names, path):
    rows, idx, coords = gazetteer(path)
    groups = [idx[k] for k in sorted(set(map(key, names))) if k in idx and len(k) >= 4]
    if len(groups) < 3:
        return []
    candidates = np.array([i for g in groups for i in g])
    points = coords[candidates]
    scale = np.array([111.0, 86.0])
    votes = np.zeros(len(points))
    for g in groups:
        votes += np.any(
            np.sum(((points[:, None] - coords[g]) * scale) ** 2, -1) < 60**2, 1
        )
    best = int(np.argmax(votes))
    if votes[best] < max(3, len(groups) * 0.55):
        return []
    distances = np.linalg.norm((coords - points[best]) * scale, axis=1)
    if any(
        distances[i] > 130 and v >= votes[best] - 1 for i, v in zip(candidates, votes)
    ):
        return []
    return [rows[i][0] for i in np.flatnonzero(distances < 70)]


def respell(match, path):
    parts = re.split(r"(,\s*(?:and\s+)?|\s+and\s+)", match[2], flags=re.I)
    names = parts[::2]
    if (
        len(names) < 4
        or not Path(path).is_file()
        or re.search(
            r"\b(?:cancelled|canceled|warning|watch|expires?|until|remains|issued|county|counties|parish|miles|hours|not|no|effect|advisory)\b",
            match[2],
            re.I,
        )
    ):
        return match[0]
    options = nearby(names, path)
    if not options:
        return match[0]
    known = {key(n): n for n in options}
    phones = {k: jellyfish.metaphone(k) for k in known}
    for i in range(0, len(parts), 2):
        name = parts[i].strip()
        k = key(name)
        if len(k) < 4 or len(name.split()) > 4 or re.search(r"\d", name):
            continue
        if k in known:
            if name.lower() != known[k].lower():
                parts[i] = known[k]
            continue
        phone = jellyfish.metaphone(k)
        scores = sorted(
            (
                (0.64 * ratio(k, t) + 0.36 * ratio(phone, phones[t]), t)
                for t in known
                if abs(len(k) - len(t)) <= 4
            ),
            reverse=True,
        )
        if (
            scores
            and scores[0][0] >= 79
            and (len(scores) == 1 or scores[0][0] - scores[1][0] >= 7)
        ):
            parts[i] = known[scores[0][1]]
    return match[1] + "".join(parts)


def format_text(s):
    s = re.sub(
        r"\b((?:warning|watch))\s*,?\s+4(?=[.,]\s+[a-z])", r"\1 for", s, flags=re.I
    )
    s = re.sub(
        r"\b([1-9]|1[0-2])[.,]?([0-5]\d)\s*([ap])\.?m\b",
        lambda m: f"{m[1]}:{m[2]} {m[3].upper()}M",
        s,
        flags=re.I,
    )
    s = re.sub(
        r"\b(eastern|central|mountain|pacific) delight time\b",
        r"\1 Daylight Time",
        s,
        flags=re.I,
    )
    return s


def correct(s, path):
    s = format_text(s)
    pattern = r"(\blocations?\b[^.!?]{0,65}?\binclude[,:]?\s+)([^.!?]{15,600})"
    return re.sub(pattern, lambda m: respell(m, path), s, flags=re.I)
