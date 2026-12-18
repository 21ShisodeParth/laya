"""Dataset loading and fixed input preparation for the Laya K-state benchmark."""
import gzip
import json
import math
import shutil
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from laya.common import build_head


def make_questions(rows):
    return {
        key: {
            "type": "choice",
            "instructions": instructions,
            "criteria": criteria,
        }
        for key, instructions, criteria in rows
    }

def prepare_daily_dialog(agent, sample, sample_seed, experiment_config):
    """Build the 21 binary decision prompts and paired conversation examples."""
    SEED = int(sample_seed)
    encoder_config = agent.model.encoder.config

    CLASS_ORDER = ["No", "Yes"]

    HEAD_MAX_LEN = int(experiment_config["head_max_len"])

    # ============================================================
    # 1. Define three semantic question families
    # ============================================================

    ACTS = {
        "inform": "provides information or makes a statement",
        "question": "asks for information",
        "directive": "requests or directs someone to take an action",
        "commissive": "commits the speaker to an action or agreement",
    }

    EMOTIONS = {
        "no emotion": "expresses no particular emotion",
        "anger": "expresses anger",
        "disgust": "expresses disgust",
        "fear": "expresses fear",
        "happiness": "expresses happiness",
        "sadness": "expresses sadness",
        "surprise": "expresses surprise",
    }

    TOPICS = [
        "Ordinary Life",
        "School Life",
        "Culture & Education",
        "Attitude & Emotion",
        "Relationship",
        "Tourism",
        "Health",
        "Work",
        "Politics",
        "Finance",
    ]


    def slug(text):
        return text.lower().replace(" & ", "_").replace(" ", "_")


    hypotheses = {}
    QUESTION_FAMILIES = {}

    for label, description in ACTS.items():
        q = f"act_{slug(label)}"
        hypotheses[q] = f"The target utterance {description}."
        QUESTION_FAMILIES[q] = "dialogue_act"

    for label, description in EMOTIONS.items():
        q = f"emotion_{slug(label)}"
        hypotheses[q] = f"The target utterance {description}."
        QUESTION_FAMILIES[q] = "emotion"

    for label in TOPICS:
        q = f"topic_{slug(label)}"
        hypotheses[q] = (
            f"The primary topic of the entire conversation is {label}."
        )
        QUESTION_FAMILIES[q] = "topic"

    questions = {
        q: {
            "type": "choice",
            "instructions": h,
            "criteria": {
                "No": "False",
                "Yes": "True",
            },
        }
        for q, h in hypotheses.items()
    }

    LABELS = list(questions)

    SEMANTIC_GROUPS = {
        family: [
            q for q in questions
            if QUESTION_FAMILIES[q] == family
        ]
        for family in ["dialogue_act", "emotion", "topic"]
    }

    assert len(questions) == 21

    print("Question families:")
    for family, qs in SEMANTIC_GROUPS.items():
        print(f"{family}: {len(qs)} questions")


    # ============================================================
    # 2. Calculate input budgets
    # ============================================================

    head_ids = [
        build_head(
            agent.tok,
            agent._to_internal(q),
            HEAD_MAX_LEN,
        )[0]
        for q in questions.values()
    ]

    HEAD_TOKENS_ALL_QUESTIONS = sum(map(len, head_ids))

    STATE_TOKEN_BUDGET = min(
        int(experiment_config["state_token_caps"]["daily_dialog"]),
        int(agent.cfg.get("max_len", 512))
        - max(map(len, head_ids))
        - 8,
    )

    MAX_LEN = (
        STATE_TOKEN_BUDGET
        + HEAD_TOKENS_ALL_QUESTIONS
        + 8
    )

    POSITION_LIMIT = int(getattr(
        encoder_config,
        "max_position_embeddings",
        MAX_LEN,
    ))

    assert 0 < STATE_TOKEN_BUDGET
    assert MAX_LEN <= POSITION_LIMIT


    def tokens(text):
        return agent.tok.encode(
            text,
            add_special_tokens=False,
        )


    # ============================================================
    # 3. Construct shared conversational states
    # ============================================================

    rng = np.random.default_rng(SEED)
    prepared_documents = []
    excluded = 0

    for _, row in sample.iterrows():

        turns = row["turns"]

        # Choose one target per conversation, independently
        # of its emotion and dialogue-act annotations.
        target_idx = int(rng.integers(len(turns)))
        target = turns[target_idx]

        act_annotations = target["dialogue_acts"]["binary"]

        assert len(act_annotations) == 1

        target_act = act_annotations[0]["intent"]
        target_emotion = target["emotion"]
        target_topic = row["topic"]

        assert target_act in ACTS
        assert target_emotion in EMOTIONS
        assert target_topic in TOPICS

        lines = []

        for i, turn in enumerate(turns):
            speaker = "A" if i % 2 == 0 else "B"
            marker = "[TARGET UTTERANCE] " if i == target_idx else ""

            lines.append(
                f"{marker}{speaker}: {turn['utterance']}"
            )

        state = "\n".join(lines)

        # Preserve the complete conversation and target utterance.
        # Exclude overlength inputs rather than truncate them.
        n_tokens = len(tokens(state))

        if n_tokens > STATE_TOKEN_BUDGET:
            excluded += 1
            continue

        positive_questions = {
            f"act_{slug(target_act)}",
            f"emotion_{slug(target_emotion)}",
            f"topic_{slug(target_topic)}",
        }

        gold = {
            q: "Yes" if q in positive_questions else "No"
            for q in questions
        }

        prepared_documents.append({
            "id": str(row["id"]),
            "state": state,
            "state_tokens": n_tokens,
            "raw_state_tokens": n_tokens,
            "gold": gold,
            "target_idx": target_idx,
        })

    assert prepared_documents

    print("\nPrepared conversations:", len(prepared_documents))
    print("Excluded overlength conversations:", excluded)
    print("State budget:", STATE_TOKEN_BUDGET)
    print("Combined head tokens:", HEAD_TOKENS_ALL_QUESTIONS)
    print("Packed max_len:", MAX_LEN)

    print("\nExample context:\n")
    print(prepared_documents[0]["state"])

    print("\nPositive labels:")
    print([
        q for q, y in prepared_documents[0]["gold"].items()
        if y == "Yes"
    ])

    # Inspect class support before benchmarking.
    label_support = pd.DataFrame([
        {
            "label": q,
            "family": QUESTION_FAMILIES[q],
            "positives": sum(
                d["gold"][q] == "Yes"
                for d in prepared_documents
            ),
        }
        for q in questions
    ])


    return {
        "questions": questions,
        "question_families": QUESTION_FAMILIES,
        "semantic_groups": SEMANTIC_GROUPS,
        "documents": prepared_documents,
        "state_token_budget": STATE_TOKEN_BUDGET,
        "head_max_len": HEAD_MAX_LEN,
        "label_support": label_support,
        "excluded_overlength": excluded,
    }


def load_other_benchmarks(sample_seed, experiment_config, cache_dir=Path("/content")):
    """Download and parse Jigsaw, ContractNLI, and MultiRC source examples."""
    global_cache_dir = Path(cache_dir)
    global_cache_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = global_cache_dir
    SUITE_SEED = int(sample_seed)
    JIGSAW_SAMPLE_SIZE = int(experiment_config["jigsaw_sample_size"])
    MULTIRC_MAX_PARAGRAPHS = int(experiment_config["multirc_max_paragraphs"])
    NLI_CLASSES = ["Entailment", "Contradiction", "NotMentioned"]
    BINARY_CLASSES = ["No", "Yes"]

    def make_questions(rows):
        return {
            key: {
                "type": "choice",
                "instructions": instructions,
                "criteria": criteria,
            }
            for key, instructions, criteria in rows
        }

    # Jigsaw official test text and released labels.
    JIGSAW_LABELS = [
        "toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"
    ]
    JIGSAW_TEXT_PATH = cache_dir / "jigsaw_test.csv"
    JIGSAW_LABEL_PATH = cache_dir / "jigsaw_test_labels.csv"
    # If the Colab runtime has reset, fetch the released Kaggle files anonymously
    # from a pinned Hugging Face mirror. No Kaggle login or file upload is needed.
    JIGSAW_MIRROR_REVISION = "78e67fb081bc05846a90e944d7bb8f2f4d36e438"
    JIGSAW_MIRROR_BASE = (
        "https://huggingface.co/datasets/Heliosoph/Jigsaw-Toxic-Comments/resolve/"
        + JIGSAW_MIRROR_REVISION + "/"
    )

    def _ensure_jigsaw_csv(csv_path, gzip_name):
        if csv_path.exists():
            return
        gz_path = cache_dir / gzip_name
        if not gz_path.exists():
            url = JIGSAW_MIRROR_BASE + gzip_name
            temporary = gz_path.with_suffix(gz_path.suffix + ".part")
            print("Downloading", gzip_name, "from the pinned Jigsaw mirror...")
            urllib.request.urlretrieve(url, temporary)
            temporary.replace(gz_path)
        temporary_csv = csv_path.with_suffix(csv_path.suffix + ".part")
        with gzip.open(gz_path, "rb") as source, open(temporary_csv, "wb") as target:
            shutil.copyfileobj(source, target)
        temporary_csv.replace(csv_path)

    _ensure_jigsaw_csv(JIGSAW_TEXT_PATH, "test.csv.gz")
    _ensure_jigsaw_csv(JIGSAW_LABEL_PATH, "test_labels.csv.gz")
    print("Jigsaw files ready:", JIGSAW_TEXT_PATH, JIGSAW_LABEL_PATH)

    jt = pd.read_csv(JIGSAW_TEXT_PATH)
    jl = pd.read_csv(JIGSAW_LABEL_PATH)
    jf = jt.merge(jl[["id", *JIGSAW_LABELS]], on="id", validate="one_to_one")
    jf = jf.dropna(subset=["comment_text"])
    jf = jf[jf[JIGSAW_LABELS].ge(0).all(axis=1)].copy()
    jf[JIGSAW_LABELS] = jf[JIGSAW_LABELS].astype(int)
    jf = jf.sample(n=min(JIGSAW_SAMPLE_SIZE, len(jf)), random_state=SUITE_SEED)
    jigsaw_rows = [
        (
            "jigsaw_" + label,
            "Does this comment meet the label definition: " + label.replace("_", " ") + "?",
            {"No": "False", "Yes": "True"},
        )
        for label in JIGSAW_LABELS
    ]
    jigsaw_questions = make_questions(jigsaw_rows)
    jigsaw_documents = [
        {
            "id": str(r.id),
            "state": str(r.comment_text),
            "gold": {
                "jigsaw_" + label: "Yes" if int(getattr(r, label)) else "No"
                for label in JIGSAW_LABELS
            },
        }
        for r in jf.itertuples(index=False)
    ]

    # ContractNLI official test split.
    CONTRACTNLI_URL = (
        "https://raw.githubusercontent.com/stanfordnlp/contract-nli/"
        "gh-pages/resources/contract-nli.zip"
    )
    CONTRACTNLI_ARCHIVE = cache_dir / "contract-nli.zip"
    if not CONTRACTNLI_ARCHIVE.exists():
        urllib.request.urlretrieve(CONTRACTNLI_URL, CONTRACTNLI_ARCHIVE)
    with ZipFile(CONTRACTNLI_ARCHIVE) as z:
        members = [name for name in z.namelist() if name.endswith("test.json")]
        if len(members) != 1:
            raise RuntimeError("Expected one test.json in the ContractNLI archive")
        contract_data = json.load(z.open(members[0]))

    contract_qids = sorted(contract_data["labels"])
    contractnli_questions = make_questions([
        (
            qid,
            "Given the contract, classify this hypothesis: "
            + contract_data["labels"][qid]["hypothesis"],
            {
                "Entailment": "The contract entails the hypothesis.",
                "Contradiction": "The contract contradicts the hypothesis.",
                "NotMentioned": "The contract does not mention the hypothesis.",
            },
        )
        for qid in contract_qids
    ])
    contractnli_documents = []
    for d in contract_data["documents"]:
        annotations = d["annotation_sets"][0]["annotations"]
        contractnli_documents.append({
            "id": str(d["id"]),
            "state": d["text"],
            "gold": {qid: annotations[qid]["choice"] for qid in contract_qids},
        })

    # MultiRC official SuperGLUE validation JSONL.
    MULTIRC_URL = "https://dl.fbaipublicfiles.com/glue/superglue/data/v2/MultiRC.zip"
    MULTIRC_ARCHIVE = cache_dir / "MultiRC.zip"
    if not MULTIRC_ARCHIVE.exists():
        urllib.request.urlretrieve(MULTIRC_URL, MULTIRC_ARCHIVE)

    multirc_documents = []
    with ZipFile(MULTIRC_ARCHIVE) as z:
        members = [name for name in z.namelist() if name.endswith("val.jsonl")]
        if len(members) != 1:
            raise RuntimeError("Expected one val.jsonl in the MultiRC archive")
        with z.open(members[0]) as f:
            for line in f:
                item = json.loads(line)
                passage = item["passage"]
                rows, gold = [], {}
                for question in passage["questions"]:
                    for answer in question["answers"]:
                        key = (
                            "multirc_p{}_q{}_a{}".format(
                                item["idx"], question["idx"], answer["idx"]
                            )
                        )
                        rows.append((
                            key,
                            "Is this candidate answer correct for the question? "
                            "Question: {} Candidate answer: {}".format(
                                question["question"], answer["text"]
                            ),
                            {"No": "False", "Yes": "True"},
                        ))
                        gold[key] = "Yes" if int(answer["label"]) == 1 else "No"
                if len(rows) >= 3:
                    multirc_documents.append({
                        "id": str(item["idx"]),
                        "state": passage["text"],
                        "gold": gold,
                        "question_rows": rows,
                    })

    multirc_documents = sorted(
        multirc_documents, key=lambda d: d["id"]
    )[:MULTIRC_MAX_PARAGRAPHS]

    print("Jigsaw labeled test comments:", len(jigsaw_documents))
    print("ContractNLI test contracts:", len(contractnli_documents))
    print("MultiRC validation paragraphs:", len(multirc_documents))
    return {
        "jigsaw_documents": jigsaw_documents,
        "jigsaw_questions": jigsaw_questions,
        "contractnli_documents": contractnli_documents,
        "contractnli_questions": contractnli_questions,
        "multirc_documents": multirc_documents,
        "nli_classes": NLI_CLASSES,
        "binary_classes": BINARY_CLASSES,
        "jigsaw_labels": JIGSAW_LABELS,
    }


def prepare_fixed_benchmarks(agent, daily, raw, experiment_config):
    """Apply fixed state budgets and construct the per-task benchmark inputs."""
    questions = daily["questions"]
    prepared_documents = daily["documents"]
    STATE_TOKEN_BUDGET = daily["state_token_budget"]
    HEAD_MAX_LEN = daily["head_max_len"]
    jigsaw_documents = raw["jigsaw_documents"]
    jigsaw_questions = raw["jigsaw_questions"]
    contractnli_documents = raw["contractnli_documents"]
    contractnli_questions = raw["contractnli_questions"]
    multirc_documents = raw["multirc_documents"]
    NLI_CLASSES = raw["nli_classes"]
    BINARY_CLASSES = raw["binary_classes"]
    EXPERIMENT_CONFIG = experiment_config
    MAX_SHARED_STATE_TOKENS = {
        "jigsaw": EXPERIMENT_CONFIG["state_token_caps"]["jigsaw"],
        "daily_dialog": STATE_TOKEN_BUDGET,
        "contract_nli": EXPERIMENT_CONFIG["state_token_caps"]["contract_nli"],
        "multirc": EXPERIMENT_CONFIG["state_token_caps"]["multirc"],
    }
    SUITE_K_VALUES = {
        "jigsaw": EXPERIMENT_CONFIG["conditions"]["jigsaw"],
        "daily_dialog": EXPERIMENT_CONFIG["conditions"]["daily_dialog"],
        "contract_nli": EXPERIMENT_CONFIG["conditions"]["contract_nli"],
    }

    def prepare_fixed(name, docs, qs, classes, k_values, state_cap):
        docs = [dict(d) for d in docs]
        head_ids = [
            build_head(agent.tok, agent._to_internal(q), HEAD_MAX_LEN)[0]
            for q in qs.values()
        ]
        head_tokens = sum(map(len, head_ids))
        positions = int(getattr(
            agent.model.encoder.config, "max_position_embeddings", 8192
        ))
        state_budget = min(state_cap, positions - head_tokens - 8)
        if state_budget <= 0:
            raise ValueError(name + ": question heads exceed the position budget")
        for d in docs:
            ids = agent.tok.encode(d["state"], add_special_tokens=False)
            d["original_state_tokens"] = len(ids)
            if len(ids) > state_budget:
                d["state"] = agent.tok.decode(
                    ids[:state_budget], skip_special_tokens=True
                )
            d["state_tokens"] = min(len(ids), state_budget)
        ks = sorted({
            int(k) for k in k_values if 0 <= int(k) <= len(qs)
        } | {len(qs)})
        return {
            "name": name, "documents": docs, "questions": qs,
            "classes": list(classes), "k_values": ks,
            "state_budget": state_budget,
            "max_len": state_budget + head_tokens + 8,
            "head_tokens": head_tokens,
        }

    fixed_benchmarks = {
        "jigsaw": prepare_fixed(
            "jigsaw", jigsaw_documents, jigsaw_questions, BINARY_CLASSES,
            SUITE_K_VALUES["jigsaw"], MAX_SHARED_STATE_TOKENS["jigsaw"],
        ),
        "daily_dialog": prepare_fixed(
            "daily_dialog",
            [{"id": d["id"], "state": d["state"], "gold": d["gold"]}
             for d in prepared_documents],
            questions, BINARY_CLASSES, SUITE_K_VALUES["daily_dialog"], STATE_TOKEN_BUDGET,
        ),
        "contract_nli": prepare_fixed(
            "contract_nli", contractnli_documents, contractnli_questions,
            NLI_CLASSES, SUITE_K_VALUES["contract_nli"],
            MAX_SHARED_STATE_TOKENS["contract_nli"],
        ),
    }

    def prepare_multirc(d):
        d = dict(d)
        qs = make_questions(d.pop("question_rows"))
        heads = [
            build_head(agent.tok, agent._to_internal(q), HEAD_MAX_LEN)[0]
            for q in qs.values()
        ]
        head_tokens = sum(map(len, heads))
        positions = int(getattr(
            agent.model.encoder.config, "max_position_embeddings", 8192
        ))
        budget = min(
            MAX_SHARED_STATE_TOKENS["multirc"], positions - head_tokens - 8
        )
        if budget <= 0:
            raise ValueError("MultiRC heads exceed the position budget")
        ids = agent.tok.encode(d["state"], add_special_tokens=False)
        d["original_state_tokens"] = len(ids)
        if len(ids) > budget:
            d["state"] = agent.tok.decode(ids[:budget], skip_special_tokens=True)
        d["state_tokens"] = min(len(ids), budget)
        d["questions"] = qs
        d["max_len"] = budget + head_tokens + 8
        d["state_budget"] = budget
        d["head_tokens"] = head_tokens
        return d

    multirc_prepared = [prepare_multirc(d) for d in multirc_documents]
    for name, spec in fixed_benchmarks.items():
        print(
            "{}: {} documents, {} decisions/document, state cap {}, k={}".format(
                name, len(spec["documents"]), len(spec["questions"]),
                spec["state_budget"], spec["k_values"],
            )
        )

    benchmark_state_rows = []
    for name, spec in fixed_benchmarks.items():
        for d in spec["documents"]:
            benchmark_state_rows.append({
                "benchmark": name,
                "document_id": str(d["id"]),
                "original_state_tokens": d["original_state_tokens"],
                "retained_state_tokens": d["state_tokens"],
                "state_truncated": d["original_state_tokens"] > d["state_tokens"],
                "state_budget": spec["state_budget"],
            })
    for d in multirc_prepared:
        benchmark_state_rows.append({
            "benchmark": "multirc",
            "document_id": str(d["id"]),
            "original_state_tokens": d["original_state_tokens"],
            "retained_state_tokens": d["state_tokens"],
            "state_truncated": d["original_state_tokens"] > d["state_tokens"],
            "state_budget": d["state_budget"],
        })
    benchmark_state_lengths = pd.DataFrame(benchmark_state_rows)
    return {
        "fixed_benchmarks": fixed_benchmarks,
        "multirc_prepared": multirc_prepared,
        "state_lengths": benchmark_state_lengths,
        "head_max_len": HEAD_MAX_LEN,
    }
