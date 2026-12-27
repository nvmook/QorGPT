"""Reconstruct complete Russian conversations from OpenAssistant message trees."""
from collections import defaultdict


def _quality(row):
    labels = row.get("labels") or {}
    if isinstance(labels, dict):
        scores = dict(zip(labels.get("name", []), labels.get("value", [])))
    else:
        scores = {x["name"]: x["value"] for x in labels}
    if any(scores.get(key, 0) >= 0.5 for key in ("spam", "lang_mismatch", "pii", "not_appropriate")):
        return 0
    return scores.get("quality", 0)


def oasst_dialogues(rows, lang="ru"):
    """Keep one reviewed path per root. Never join siblings or skip a missing turn."""
    children = defaultdict(list)
    for row in rows:
        if (row["lang"] != lang or row["deleted"] or row["synthetic"]
                or not row["review_result"] or not row["text"].strip()):
            continue
        quality = _quality(row)
        if quality < 0.5 or (row["role"] == "assistant" and row["rank"] not in (0, None)):
            continue
        children[row["parent_id"]].append((quality, row["message_id"], row["role"], row["text"]))

    # Keep only paths reachable from accepted roots, regardless of input order.
    for root in sorted(children[None]):
        stack = [(root, [], 0.0)]
        best = (0, 0.0)
        chosen = None
        while stack:
            (score, key, role, text), history, total = stack.pop()
            if role != ("assistant" if len(history) % 2 else "prompter"):
                continue
            messages = history + [dict(role="user" if role == "prompter" else role, content=text)]
            total += score
            if role == "assistant" and (len(messages), total) > best:
                chosen, best = messages, (len(messages), total)
            for child in sorted(children.get(key, ())):
                stack.append((child, messages, total))
        if chosen:
            yield {"messages": chosen}
