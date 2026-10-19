import json
import os
import random
from collections import defaultdict

import ir_datasets
from datasets import load_dataset
from tqdm import tqdm



TOP200_FILE = (
    "rank.msmarco_train_repllama_negatives.txt"
)

AUG_DATASET_PATH = (
"tevatron/msmarco-passage-aug"
)

CORPUS_PATH = (
    "tevatron/msmarco-passage-corpus/"
)

OUTPUT_DIR = (
    "tevatron/msmarco_hardneg/"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "train.jsonl"
)

NUM_HARD_NEGATIVES = 15


RANDOM_SEED = 12345

random.seed(RANDOM_SEED)

print()
print("=" * 80)
print("1. Loading Tevatron msmarco-passage-aug")
print("=" * 80)


import json

TRAIN_FILE = (
    "msmarco-passage-aug/train.jsonl"
)

train_examples = []

with open(TRAIN_FILE, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            train_examples.append(json.loads(line))

irds = ir_datasets.load(
    "msmarco-passage/train/judged"
)


positive_lookup = defaultdict(set)

for qrel in tqdm(
    irds.qrels_iter(),
    desc="Reading qrels"
):

    if qrel.relevance > 0:

        qid = int(qrel.query_id)
        pid = int(qrel.doc_id)

        positive_lookup[qid].add(pid)

corpus = []

with open(    "tevatron/msmarco-passage-corpus/corpus.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            corpus.append(json.loads(line))

doc_lookup = {}

for example in tqdm(
    corpus,
    desc="Building document lookup"
):

    docid = int(example["docid"])

    doc_lookup[docid] = {
        "docid": str(docid),
        "title": example["title"],
        "text": example["text"],
    }


rankings = defaultdict(list)

with open(
    TOP200_FILE,
    "r",
    encoding="utf-8"
) as f:

    for line_number, line in enumerate(
        f,
        start=1
    ):

        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) < 3:

            raise ValueError(
                f"Malformed line {line_number}: "
                f"{line}"
            )

        qid = int(parts[0])
        docid = int(parts[1])

        # Score is not needed for dataset construction.
        # We nevertheless parse it to validate the file.
        score = float(parts[2])

        rankings[qid].append(docid)


print(
    f"Queries in RepLLaMA run: "
    f"{len(rankings)}"
)


run_sizes = [
    len(docs)
    for docs in rankings.values()
]

print(
    f"Minimum results/query: "
    f"{min(run_sizes)}"
)

print(
    f"Maximum results/query: "
    f"{max(run_sizes)}"
)

print(
    f"Average results/query: "
    f"{sum(run_sizes) / len(run_sizes):.2f}"
)

bad_run_queries = [
    qid
    for qid, docs in rankings.items()
    if len(docs) != 200
]

if bad_run_queries:

    print(
        f"WARNING: "
        f"{len(bad_run_queries)} queries "
        f"do not have exactly 200 results."
    )

else:

    print(
        "All queries have exactly 200 results."
    )

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


num_written = 0
num_no_run = 0
num_no_qrel = 0
num_not_enough_negatives = 0
num_missing_negative_doc = 0
num_missing_positive_doc = 0

positive_found_in_top200 = 0
positive_not_found_in_top200 = 0


with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as fout:

    for example in tqdm(
        train_examples,
        desc="Creating training examples"
    ):

        qid = int(example["query_id"])

        if qid not in positive_lookup:

            num_no_qrel += 1
            continue

        if qid not in rankings:

            num_no_run += 1
            continue

        positive_ids = positive_lookup[qid]


        original_positive_passages = (
            example["positive_passages"]
        )


        if not original_positive_passages:

            num_no_qrel += 1
            continue

        positive_passage = (
            original_positive_passages[0]
        )


        positive_id = int(
            positive_passage["docid"]
        )

        if positive_id not in positive_ids:

            print()
            print(
                "WARNING:"
            )
            print(
                f"Query {qid}: "
                f"positive docid {positive_id} "
                f"is not present in MS MARCO qrels."
            )
            continue

        if positive_id not in doc_lookup:

            num_missing_positive_doc += 1
            continue


        retrieved_docs = rankings[qid]

        retrieved_docs = list(
            dict.fromkeys(retrieved_docs)
        )


        found_positive = any(
            docid in positive_ids
            for docid in retrieved_docs
        )

        if found_positive:

            positive_found_in_top200 += 1

        else:

            positive_not_found_in_top200 += 1

        candidate_negatives = [
            docid
            for docid in retrieved_docs
            if docid not in positive_ids
        ]


        if len(candidate_negatives) < NUM_HARD_NEGATIVES:

            num_not_enough_negatives += 1
            continue


        hard_negative_ids = random.sample(
            candidate_negatives,
            NUM_HARD_NEGATIVES
        )


        missing_negative_ids = [
            docid
            for docid in hard_negative_ids
            if docid not in doc_lookup
        ]


        if missing_negative_ids:

            num_missing_negative_doc += 1
            continue


        negative_passages = [
            doc_lookup[docid]
            for docid in hard_negative_ids
        ]


        positive_passage = doc_lookup[positive_id]


        assert len(
            negative_passages
        ) == 15


        negative_ids_set = {
            int(p["docid"])
            for p in negative_passages
        }


        assert (
            positive_id
            not in negative_ids_set
        )


        assert not (
            negative_ids_set
            & positive_ids
        )


        assert (
            len(negative_ids_set)
            == len(negative_passages)
        )


        

        output_example = {

            "query_id": str(qid),

            "query": example["query"],

            "positive_passages": [
                positive_passage
            ],

            "negative_passages":
                negative_passages,
        }




        fout.write(
            json.dumps(
                output_example,
                ensure_ascii=False
            )
            + "\n"
        )


        num_written += 1


