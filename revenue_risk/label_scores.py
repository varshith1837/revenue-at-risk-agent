"""Score negative aspects against independently completed human labels."""
import csv
from pathlib import Path

def score(db, path: Path):
    tp = fp = fn = checked = pending = 0
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if not row['reviewer_initials'].strip():
                continue
            key = row['review_key']
            if not db.one("SELECT 1 FROM extractions WHERE review_key=? AND provider='ollama' AND status='llm'", (key,)):
                pending += 1
                continue
            expected = {x.strip() for x in row['human_gold_aspects_semicolon'].split(';') if x.strip()}
            actual = {x['aspect'] for x in db.query("SELECT aspect FROM mentions WHERE review_key=? AND polarity='negative'", (key,))}
            checked += 1
            tp += len(expected & actual)
            fp += len(actual - expected)
            fn += len(expected - actual)
    return dict(checked=checked, pending=pending, true_positive=tp, false_positive=fp,
                false_negative=fn, precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None)
