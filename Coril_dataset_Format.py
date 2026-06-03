import os
import json
import pandas as pd

# =========================================================
# CONFIG
# =========================================================

DATA_ROOT  = "./coril_dataset"
OUTPUT_DIR = "./coril_formatted"
DOMAINS    = ["GEN", "HLT", "GOV"]

# =========================================================
# CORIL → MODEL LANGUAGE CODES
# =========================================================

CORIL_TO_SHORT = {
    "HI": "hin",
    "GU": "guj",
    "KS": "kas",
    "TE": "tel",
    "KN": "kan",
    "PA": "pan",
    "OR": "ory",
    "UR": "urd",
    "SD": "snd",
    "DG": "doi",
    "EN": "eng",
}

# =========================================================
# FIND TEST FILES
# =========================================================

test_jobs = []

for pair_folder in sorted(os.listdir(DATA_ROOT)):

    pair_path = os.path.join(DATA_ROOT, pair_folder)

    if not os.path.isdir(pair_path):
        continue

    if "-" not in pair_folder:
        continue

    src_code, tgt_code = pair_folder.split("-")
    src_code = src_code.upper()
    tgt_code = tgt_code.upper()

    if src_code not in CORIL_TO_SHORT:
        print(f"⚠️  Unknown source code: {src_code}")
        continue

    if tgt_code not in CORIL_TO_SHORT:
        print(f"⚠️  Unknown target code: {tgt_code}")
        continue

    src_short = CORIL_TO_SHORT[src_code]
    tgt_short = CORIL_TO_SHORT[tgt_code]

    for domain in DOMAINS:

        domain_path = os.path.join(pair_path, domain)

        if not os.path.exists(domain_path):
            continue

        for fname in os.listdir(domain_path):

            split = None
            if fname.endswith("_train.txt"):
                split = "train"
            elif fname.endswith("_test.txt"):
                split = "test"
            elif fname.endswith("_dev.txt"):
                split = "dev"
            else:
                continue

            test_jobs.append({
                "src_short":  src_short,
                "tgt_short":  tgt_short,
                "domain":     domain,
                "split":      split,
                "file_path":  os.path.join(domain_path, fname),
            })

print(f"Found {len(test_jobs)} test files\n")

# =========================================================
# SAVE LOOP
# =========================================================

for job in test_jobs:

    src_short = job["src_short"]
    tgt_short = job["tgt_short"]
    domain    = job["domain"]
    split     = job["split"]
    file_path = job["file_path"]

    print(f"Processing {src_short}-{tgt_short} | {domain} | {split}")

    # -----------------------------------------------------
    # LOAD TSV
    # -----------------------------------------------------

    df = pd.read_csv(
        file_path,
        sep="\t",
        header=None,
        names=["src", "tgt"],
    )

    src_sentences = df["src"].fillna("").astype(str).tolist()
    tgt_sentences = df["tgt"].fillna("").astype(str).tolist()

    print(f"  Loaded {len(src_sentences)} samples")

    # -----------------------------------------------------
    # BUILD OUTPUT RECORD
    # -----------------------------------------------------

    record = {
        "source_lang": src_short,
        "target_lang": tgt_short,
        "domain":      domain,
        "split":       split,
        "source":      src_sentences,
        "target":      tgt_sentences,
    }

    # -----------------------------------------------------
    # SAVE  →  coril/<src>-<tgt>/<DOMAIN>_<split>.json
    # -----------------------------------------------------

    pair_dir = os.path.join(OUTPUT_DIR, f"{src_short}-{tgt_short}")
    os.makedirs(pair_dir, exist_ok=True)

    out_path = os.path.join(pair_dir, f"{domain}_{split}.json")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=4, ensure_ascii=False)

    print(f"  ✓ Saved → {out_path}")

print("\n✅ Done.")