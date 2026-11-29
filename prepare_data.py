"""Prepare answerable, concise English QA from ClaimRAG-LAW's GDPR subset."""

import argparse
from collections import Counter
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import random
import re
from urllib.request import urlopen


REVISION = "22ffd485c076f7da780d087a047e97d3ba781044"
SOURCE_URL = (
    "https://huggingface.co/datasets/SNTSVV/ClaimRAG-LAW/raw/"
    f"{REVISION}/GDPR-RAG-LAW.json"
)
MAX_ANSWER_WORDS = 120
REVIEWED_EXCLUSIONS = {
    17: "question_has_misleading_article_reference",
    19: "question_depends_on_external_context",
}
# These pairs cover the same question intent despite substantially different phrasing.
REVIEWED_NEAR_DUPLICATES = (
    (1, 6), (9, 10, 11, 12, 18), (20, 24), (26, 27, 29, 30),
    (43, 54), (52, 55, 58), (78, 79, 80, 83, 84, 85, 86),
    (87, 89, 91, 93, 100, 102, 103, 105, 106, 109, 110, 112, 115, 122, 141),
    (96, 98, 101, 111),
    (107, 108, 114, 116, 117, 119, 129, 130, 133, 134, 145),
    (125, 128, 131, 132, 138, 139), (142, 147),
)
CONTEXT_REFERENCE = re.compile(
    r"\b(?:this|the above|the given|the provided|the referenced) "
    r"(?:provision|passage|clause|paragraph|excerpt|section|text|article)\b"
    r"|\b(?:these provisions|the text above|the text provided)\b",
    flags=re.IGNORECASE,
)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_source(path):
    if not path.exists():
        with urlopen(SOURCE_URL, timeout=20) as response:
            raw = response.read()
        # Validate a download before persisting it as a source input.
        source_rows(raw)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    raw = path.read_bytes()
    return source_rows(raw), hashlib.sha256(raw).hexdigest()


def source_rows(raw):
    root = json.loads(raw.decode("utf-8-sig"))
    rows = root
    if isinstance(root, dict):
        lists = [value for value in root.values() if isinstance(value, list)]
        rows = lists[0] if len(lists) == 1 else None
    if not rows or not isinstance(rows, list):
        raise ValueError("Expected a non-empty list of ClaimRAG-LAW samples.")
    required = {"query_id", "query", "gt_answer", "answer_correctness"}
    for row in rows:
        if not isinstance(row, dict) or not required.issubset(row):
            raise ValueError("A sample is missing required ClaimRAG-LAW fields.")
    ids = [row["query_id"] for row in rows]
    if any(type(sample_id) is not int for sample_id in ids) or len(set(ids)) != len(ids):
        raise ValueError("Expected unique integer query IDs.")
    return rows


def clean_text(text):
    return " ".join(text.split()) if isinstance(text, str) else ""


def standalone(question):
    # A numbered article or recital can resolve references within the question.
    explicit_reference = re.search(r"\b(?:Article|Recital)\s+\d+", question, re.I)
    return not CONTEXT_REFERENCE.search(question) or explicit_reference is not None


def select_samples(rows):
    selected = []
    exclusions = {}
    for row in rows:
        sample_id = row["query_id"]
        question, answer = clean_text(row["query"]), clean_text(row["gt_answer"])
        if row["answer_correctness"] != "Correct":
            reason = "label_" + str(row["answer_correctness"])
        elif not question or not answer:
            reason = "empty_input_or_target"
        elif sample_id in REVIEWED_EXCLUSIONS:
            reason = REVIEWED_EXCLUSIONS[sample_id]
        elif not standalone(question):
            reason = "question_depends_on_external_context"
        elif len(answer.split()) > MAX_ANSWER_WORDS:
            reason = "answer_over_word_limit"
        else:
            selected.append({"id": f"gdpr-{sample_id:03d}", "question": question, "answer": answer})
            continue
        exclusions[str(sample_id)] = reason
    return sorted(selected, key=lambda item: item["id"]), exclusions


def normalized(text):
    text = text.casefold().replace("general data protection regulation (gdpr)", "gdpr")
    text = text.replace("general data protection regulation", "gdpr")
    return " ".join(re.findall(r"[a-z0-9]+", text))


def similar(left, right):
    if left == right:
        return True
    left_words, right_words = set(left.split()), set(right.split())
    overlap = len(left_words & right_words) / max(1, len(left_words | right_words))
    return overlap >= 0.72 or SequenceMatcher(None, left, right, autojunk=False).ratio() >= 0.86


def grouped_samples(samples):
    questions = [normalized(item["question"]) for item in samples]
    answers = [normalized(item["answer"]) for item in samples]
    groups = [[index] for index in range(len(samples))]
    group_for = list(range(len(samples)))
    reviewed_group = {f"gdpr-{sample_id:03d}": group
                      for group, ids in enumerate(REVIEWED_NEAR_DUPLICATES)
                      for sample_id in ids}
    for right in range(len(samples)):
        for left in range(right):
            left_review = reviewed_group.get(samples[left]["id"])
            right_review = reviewed_group.get(samples[right]["id"])
            same_review = left_review is not None and left_review == right_review
            if not (same_review or answers[left] == answers[right]
                    or similar(questions[left], questions[right])):
                continue
            left_group, right_group = group_for[left], group_for[right]
            if left_group != right_group:
                members = groups[right_group]
                groups[left_group].extend(members)
                for member in members:
                    group_for[member] = left_group
                groups[right_group] = []
    return [[samples[index] for index in group] for group in groups if group]


def split_groups(groups, seed):
    if len(groups) < 3:
        raise ValueError("At least three independent groups are needed for train, validation and test.")
    groups = list(groups)
    random.Random(seed).shuffle(groups)
    groups.sort(key=len, reverse=True)
    size = sum(map(len, groups))
    targets = {"train": 0.8 * size, "val": 0.1 * size, "test": 0.1 * size}
    splits = {name: [] for name in targets}
    assignment = {}
    for index, group in enumerate(groups):
        empty_splits = [name for name, rows in splits.items() if not rows]
        available = empty_splits if len(empty_splits) == len(groups) - index else splits
        name = max(available, key=lambda split: targets[split] - len(splits[split]))
        splits[name].extend(group)
        assignment[group[0]["id"]] = {"split": name, "ids": sorted(item["id"] for item in group)}
    for rows in splits.values():
        rows.sort(key=lambda item: item["id"])
    return splits, assignment


def prepare(source, output, seed):
    rows, sha256 = load_source(source)
    selected, exclusions = select_samples(rows)
    groups = grouped_samples(selected)
    splits, assignment = split_groups(groups, seed)
    if len(splits["test"]) < 5:
        raise ValueError("The assignment requires analysis of at least five test questions.")
    for name, samples in splits.items():
        write_json(output / f"{name}.json", samples)
    report = {
        "dataset": "SNTSVV/ClaimRAG-LAW (GDPR; Das, Abualhaija and Bianculli)",
        "source_url": SOURCE_URL,
        "source_sha256": sha256,
        "license": "CC BY 4.0",
        "seed": seed,
        "raw_count": len(rows),
        "label_counts": dict(Counter(row["answer_correctness"] for row in rows)),
        "kept_count": len(selected),
        "exclusions_by_reason": dict(Counter(exclusions.values())),
        "split_counts": {name: len(items) for name, items in splits.items()},
        "group_count": len(groups),
        "multi_sample_group_count": sum(len(group) > 1 for group in groups),
        "reviewed_near_duplicate_groups": REVIEWED_NEAR_DUPLICATES,
        "max_answer_words": MAX_ANSWER_WORDS,
        "answer_word_range": [min(len(row["answer"].split()) for row in selected),
                              max(len(row["answer"].split()) for row in selected)],
        "group_assignments": assignment,
        "excluded_source_ids": exclusions,
    }
    write_json(output / "preprocessing_audit.json", report)
    print(json.dumps({"raw": len(rows), "kept": len(selected), **report["split_counts"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/raw/GDPR-RAG-LAW.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.source, args.output, args.seed)


if __name__ == "__main__":
    main()
