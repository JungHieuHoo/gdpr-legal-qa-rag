"""Prepare answerable, concise English GDPR QA datasets (baseline or expanded ~1,000 samples)."""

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
MIN_ANSWER_WORDS_SUPPLEMENTAL = 25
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
NON_GDPR_REGULATION_RE = re.compile(
    r"\b(?:clinical trials regulation|ctr\b|nis2|ai act|dora\b|"
    r"digital services act|digital markets act|uk gdpr|dpa 2018|ccpa|hipaa)\b",
    flags=re.IGNORECASE,
)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_source(path):
    if not path.exists():
        with urlopen(SOURCE_URL, timeout=20) as response:
            raw = response.read()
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
    explicit_reference = re.search(r"\b(?:Article|Recital)\s+\d+", question, re.I)
    return not CONTEXT_REFERENCE.search(question) or explicit_reference is not None


def select_claimrag_samples(rows):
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
            selected.append({
                "id": f"gdpr-{sample_id:03d}",
                "source": "claimrag_law",
                "question": question,
                "answer": answer,
            })
            continue
        exclusions[str(sample_id)] = reason
    return sorted(selected, key=lambda item: item["id"]), exclusions


def select_ayi_samples(path):
    if not path.exists():
        return [], 0
    rows = json.loads(path.read_text(encoding="utf-8"))
    selected = []
    idx = 0
    for row in rows:
        q = clean_text(row.get("question", ""))
        a = clean_text(row.get("answer", ""))
        if not q or not a:
            continue
        if not standalone(q) or len(a.split()) > MAX_ANSWER_WORDS:
            continue
        idx += 1
        selected.append({
            "id": f"ayi-{idx:03d}",
            "source": "ayi_gdpr_en",
            "question": q,
            "answer": a,
        })
    return selected, len(rows)


def extract_concise_answer(text, min_words=MIN_ANSWER_WORDS_SUPPLEMENTAL, max_words=MAX_ANSWER_WORDS):
    """Strip markdown and extract a concise, complete-sentence legal answer within max_words."""
    if not isinstance(text, str) or not text.strip():
        return ""
    lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.match(r"^#{1,6}\s+", line) or re.match(r"^[-_=*]{3,}$", line):
            continue
        # Remove leading list bullets / numbers and markdown emphasis
        line = re.sub(r"^[-*•]\s+", "", line)
        line = re.sub(r"^\d+\.\s+", "", line)
        line = re.sub(r"\*\*|__|`|~~", "", line)
        line = re.sub(r"\*([^*\n]+)\*", r"\1", line)
        line = re.sub(r"\s+", " ", line).strip()
        if line:
            lines.append(line)

    out_parts = []
    words = 0
    for line in lines:
        # Skip short lead-in lines ending with a colon (e.g., "Here are the steps:")
        if line.endswith(":") and len(line.split()) < 30:
            continue
        sents = re.split(r"(?<=[.!?])\s+", line)
        for sent in sents:
            sent = re.sub(r"^\d+\.\s+", "", sent).strip()
            if not sent or sent.endswith(":"):
                continue
            # Ensure sentence ends cleanly with punctuation
            if sent[-1] not in ".!?":
                continue
            w = len(sent.split())
            if words + w > max_words:
                if words >= min_words:
                    return " ".join(out_parts)
                break
            out_parts.append(sent)
            words += w
            if words >= 80:
                return " ".join(out_parts)
    result = " ".join(out_parts)
    if len(result.split()) < min_words:
        return ""
    return result


def select_cycloevan_samples(path, needed_count, existing_norm_questions, seed):
    if not path.exists() or needed_count <= 0:
        return [], 0, {}
    rows = json.loads(path.read_text(encoding="utf-8"))
    candidates = []
    excluded = Counter()
    seen_local = set(existing_norm_questions)

    for idx, row in enumerate(rows, start=1):
        q = clean_text(row.get("input", ""))
        raw_out = row.get("output", "")
        if not q or not isinstance(raw_out, str) or not raw_out.strip():
            excluded["empty_input_or_target"] += 1
            continue
        if NON_GDPR_REGULATION_RE.search(q):
            excluded["non_gdpr_regulation"] += 1
            continue
        if not standalone(q):
            excluded["question_depends_on_external_context"] += 1
            continue
        nq = normalized(q)
        if not nq or nq in seen_local:
            excluded["exact_duplicate_question"] += 1
            continue
        ans = extract_concise_answer(raw_out)
        if not ans:
            excluded["could_not_extract_concise_answer"] += 1
            continue
        if len(ans.split()) > MAX_ANSWER_WORDS:
            excluded["answer_over_word_limit"] += 1
            continue
        seen_local.add(nq)
        candidates.append({
            "id": f"cyc-{idx:04d}",
            "source": "cycloevan_gdpr_sft",
            "question": q,
            "answer": ans,
        })

    rng = random.Random(seed)
    rng.shuffle(candidates)
    selected = sorted(candidates[:needed_count], key=lambda item: item["id"])
    return selected, len(rows), dict(excluded)


def normalized(text):
    text = text.casefold().replace("general data protection regulation (gdpr)", "gdpr")
    text = text.replace("general data protection regulation", "gdpr")
    return " ".join(re.findall(r"[a-z0-9]+", text))


def similar(left, right, left_words, right_words):
    if left == right:
        return True
    union_len = len(left_words | right_words)
    if union_len == 0:
        return False
    overlap = len(left_words & right_words) / union_len
    if overlap >= 0.72:
        return True
    # Fast pre-filter before SequenceMatcher so N=1000 runs in <1s
    if overlap < 0.45:
        return False
    return SequenceMatcher(None, left, right, autojunk=False).ratio() >= 0.86


def grouped_samples(samples):
    questions = [normalized(item["question"]) for item in samples]
    q_words = [set(q.split()) for q in questions]
    answers = [normalized(item["answer"]) for item in samples]
    groups = [[index] for index in range(len(samples))]
    group_for = list(range(len(samples)))
    reviewed_group = {
        f"gdpr-{sample_id:03d}": group
        for group, ids in enumerate(REVIEWED_NEAR_DUPLICATES)
        for sample_id in ids
    }
    for right in range(len(samples)):
        for left in range(right):
            left_review = reviewed_group.get(samples[left]["id"])
            right_review = reviewed_group.get(samples[right]["id"])
            same_review = left_review is not None and left_review == right_review
            if not (
                same_review
                or answers[left] == answers[right]
                or similar(questions[left], questions[right], q_words[left], q_words[right])
            ):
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


def prepare(source, ayi_source, cyc_source, output, seed, target_total, baseline_only):
    rows, sha256 = load_source(source)
    claimrag_selected, claimrag_exclusions = select_claimrag_samples(rows)

    selected = list(claimrag_selected)
    sources_meta = {
        "claimrag_law": {
            "dataset": "SNTSVV/ClaimRAG-LAW (GDPR; Das, Abualhaija and Bianculli)",
            "source_url": SOURCE_URL,
            "source_sha256": sha256,
            "license": "CC BY 4.0",
            "raw_count": len(rows),
            "kept_count": len(claimrag_selected),
            "exclusions_by_reason": dict(Counter(claimrag_exclusions.values())),
        }
    }

    if not baseline_only:
        ayi_selected, ayi_raw = select_ayi_samples(ayi_source)
        selected.extend(ayi_selected)
        sources_meta["ayi_gdpr_en"] = {
            "dataset": "AYI-NEDJIMI/gdpr-en (QA subset)",
            "source_url": "https://huggingface.co/datasets/AYI-NEDJIMI/gdpr-en",
            "source_sha256": file_sha256(ayi_source) if ayi_source.exists() else None,
            "license": "Apache-2.0",
            "raw_count": ayi_raw,
            "kept_count": len(ayi_selected),
        }

        existing_norm_q = {normalized(item["question"]) for item in selected}
        needed = max(0, target_total - len(selected))
        cyc_selected, cyc_raw, cyc_excl = select_cycloevan_samples(
            cyc_source, needed, existing_norm_q, seed
        )
        selected.extend(cyc_selected)
        sources_meta["cycloevan_gdpr_sft"] = {
            "dataset": "cycloevan/gdpr-sft-2277-combined (concise answer extraction)",
            "source_url": "https://huggingface.co/datasets/cycloevan/gdpr-sft-2277-combined",
            "source_sha256": file_sha256(cyc_source) if cyc_source.exists() else None,
            "license": "Apache-2.0",
            "raw_count": cyc_raw,
            "kept_count": len(cyc_selected),
            "exclusions_by_reason": cyc_excl,
        }

    groups = grouped_samples(selected)
    splits, assignment = split_groups(groups, seed)
    if len(splits["test"]) < 5:
        raise ValueError("The assignment requires analysis of at least five test questions.")
    for name, samples in splits.items():
        write_json(output / f"{name}.json", samples)

    split_source_counts = {
        name: dict(Counter(item["source"] for item in items))
        for name, items in splits.items()
    }
    report = {
        "mode": "baseline_only" if baseline_only else "expanded_gdpr_v2",
        "seed": seed,
        "target_total": len(selected) if baseline_only else target_total,
        "total_kept": len(selected),
        "split_counts": {name: len(items) for name, items in splits.items()},
        "split_source_counts": split_source_counts,
        "group_count": len(groups),
        "multi_sample_group_count": sum(len(group) > 1 for group in groups),
        "max_answer_words": MAX_ANSWER_WORDS,
        "answer_word_range": [
            min(len(row["answer"].split()) for row in selected),
            max(len(row["answer"].split()) for row in selected),
        ],
        "sources": sources_meta,
        "group_assignments": assignment,
        "excluded_claimrag_ids": claimrag_exclusions,
    }
    write_json(output / "preprocessing_audit.json", report)
    print(json.dumps({
        "mode": report["mode"],
        "kept": len(selected),
        "splits": report["split_counts"],
        "split_sources": split_source_counts,
        "groups": len(groups),
        "multi_groups": report["multi_sample_group_count"],
        "word_range": report["answer_word_range"],
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/raw/GDPR-RAG-LAW.json"))
    parser.add_argument("--ayi-source", type=Path, default=Path("data/raw/ayi_gdpr_en.json"))
    parser.add_argument("--cyc-source", type=Path, default=Path("data/raw/cycloevan_gdpr_sft.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-total", type=int, default=1000)
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    prepare(
        args.source,
        args.ayi_source,
        args.cyc_source,
        args.output,
        args.seed,
        args.target_total,
        args.baseline_only,
    )


if __name__ == "__main__":
    main()
