import os
import sys

# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__),"..")))

import json
import torch
from datasets import load_dataset 
from dotenv import load_dotenv
from huggingface_hub import login

from bhashaverse_FT.hf_inference import translate_batch, language_mapping 

load_dotenv()
login(token=os.getenv("HF_TOKEN"))

# 2. Setup Dataset
ds = load_dataset("ai4bharat/IN22-Gen", split='test')
not_lang_pairs = {'context', 'source', 'url', 'domain', 'num_words', 'bucket'}
in22_lang_pairs = [x for x in ds.column_names if x not in not_lang_pairs]

# 3. Create a Reverse Mapping (FLORES-200 -> Short Code)
# This handles the 'hin_Deva' -> 'hin' conversion automatically
flores_to_short = {v: k for k, v in language_mapping.items()}

OUTPUT_FILE = "hf_infer_in22.json"
results = {}

# Load existing progress
if os.path.exists(OUTPUT_FILE):
    with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
        try:
            results = json.load(f)
            print(f"Resuming. Found {len(results)} source languages in checkpoint.")
        except:
            results = {}

# 4. Main Translation Loop
for src_lang in in22_lang_pairs:
    if src_lang not in results:
        results[src_lang] = {}

    for tgt_lang in in22_lang_pairs:
        if src_lang == tgt_lang:
            continue
        
        # Checkpoint Skip
        pair_key = f"{src_lang}-{tgt_lang}"
        if results[src_lang].get(pair_key):
            print(f"Skipping {pair_key}")
            continue

        print(f"Translating: {src_lang} -> {tgt_lang}")

        try:
            # Map 'hin_Deva' back to 'hin' for your inference script
            src_short = flores_to_short[src_lang]
            tgt_short = flores_to_short[tgt_lang]

            # Run Batch Translation
            # Note: ds[src_lang] is a list of strings
            out = translate_batch(ds[src_lang], src_short, tgt_short, batch_size=16)
            
            results[src_lang][pair_key] = out

            # Save after every successful language pair
            with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=4, ensure_ascii=False)
            print(f"Saved progress for {pair_key}")

        except KeyError as e:
            print(f"⚠️ Language code {e} not found in language_mapping. Skipping.")
        except Exception as e:
            print(f"❌ Error during {src_lang} -> {tgt_lang}: {e}")
            continue
