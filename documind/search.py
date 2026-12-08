"""Local hybrid ranking and verbatim excerpt selection for passage search."""
import re

import numpy as np


# Keep names, numbers and codes. Drop conversational words which match many unrelated passages.
_QUERY_FILLER = frozenset("""
a an and are as at be by can could did do does find for from give how i in is it me
my of on or our please reference references search show tell that the their there
these this to was we what when where which who will with would you your about says
say said according file files document documents mention mentions mentioned
""".split())


def terms(text):
    return set(re.findall(r"[^\W_]+", text.casefold())) - _QUERY_FILLER


def passage_matches(question, rows, similarities, encode):
    """Rank the scoped corpus, then find a verbatim excerpt within each best passage."""
    if not rows:
        return []
    query_terms = terms(question)
    tokens = [terms(row[2]) for row in rows]
    weights = {term: 1 + np.log((len(rows) + 1) / (1 + sum(term in t for t in tokens)))
               for term in query_terms}
    total = sum(weights.values()) or 1
    def overlap(words):
        return sum(weights[word] for word in words & query_terms) / total

    normalized = " ".join(question.casefold().split()).strip(" ?.!")
    scored = []
    for i, (_, _, text) in enumerate(rows):
        lexical = overlap(tokens[i])
        exact = bool(normalized and query_terms and normalized in " ".join(text.casefold().split()))
        semantic = float(similarities[i])
        if not exact and semantic < 0.36 and lexical < 0.50:
            continue
        score = 0.64 * semantic + 0.36 * lexical + 0.20 * exact
        scored.append((score, i))
    scored.sort(key=lambda pair: -pair[0])
    selected = []
    seen = set()
    for score, i in scored:
        if score < scored[0][0] - 0.25 or len(selected) == 5:
            break
        name, label, text = rows[i]
        signature = (name, label, " ".join(text.split()))
        if signature in seen:
            continue
        seen.add(signature)
        selected.append(rows[i])
    if not selected:
        return []

    windows = []
    ranges = []
    for _, _, text in selected:
        start = len(windows)
        for sentence in re.split(r"(?<=[.!?。！？])\s+|\n+", text):
            words = list(re.finditer(r"\S+", sentence))
            for pos in range(0, len(words), 38):
                end = min(pos + 50, len(words))
                windows.append(sentence[words[pos].start():words[end - 1].end()])
                if end == len(words):
                    break
        ranges.append((start, len(windows)))
    relevance = encode(windows) if windows else []
    matches = []
    for row, (start, end) in zip(selected, ranges):
        if end > start:
            best = max(range(start, end), key=lambda j: 0.65 * relevance[j] + 0.35 * overlap(terms(windows[j])))
            matches.append((*row, windows[best]))
    return matches
