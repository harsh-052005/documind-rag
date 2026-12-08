"""Select evidence independently per file before combining the results."""
import re

import numpy as np


def is_overview(question):
    return bool(re.search(
        r"\b(summari[sz]e|summar(?:y|ies)|overview|recap|main (?:ideas|points)|key takeaways)\b",
        question, re.IGNORECASE,
    ))


def select_passages(library, keys, query, overview):
    groups = []
    for key in keys:
        item = library[key]
        chunks = item["chunks"]
        scores = item["vectors"] @ query
        if overview:
            # A general summary query has little semantic signal. Sample across the file.
            indices = np.linspace(0, len(chunks) - 1, min(4, len(chunks)), dtype=int)
        else:
            indices = np.argsort(-scores, kind="stable")[:4]
        groups.append([(float(scores[i]), item["name"], *chunks[i]) for i in indices])
    if overview:
        rows = [row for group in groups for row in group]
    else:
        # Reserve one result per file and fill extra slots with the strongest matches.
        rows = [group[0] for group in groups]
        extra = sorted((row for group in groups for row in group[1:]), reverse=True)
        rows.extend(extra[:max(0, 4 - len(rows))])
        rows.sort(key=lambda row: row[0], reverse=True)
    return [row[1:] for row in rows]
