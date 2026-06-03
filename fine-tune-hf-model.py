#!/usr/bin/env python
# coding: utf-8
# Single GPU: CUDA_VISIBLE_DEVICES=0 python lora_finetune.py
# Two GPU:    torchrun --nproc_per_node=2 lora_finetune.py

import argparse
import json
import os
import glob
import tempfile
import torch
from datasets import load_dataset, Dataset as HFDataset
from transformers import (
    MBartForConditionalGeneration,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    EarlyStoppingCallback,
)
from dotenv import load_dotenv
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from fairseq_tokenizer import FairseqTokenizer
from dataset_loader import MultilingualDataset
from huggingface_hub import hf_hub_download

load_dotenv()

LANGUAGE_MAPPING = {
    "asm": "asm_Beng", "ben": "ben_Beng", "ban": "ben_Beng",
    "brx": "brx_Deva", "doi": "doi_Deva", "gom": "gom_Deva",
    "guj": "guj_Gujr", "hin": "hin_Deva", "kan": "kan_Knda",
    "kas_arab": "kas_Arab", "kas": "kas_Arab", "kas_deva": "kas_Deva",
    "mai": "mai_Deva", "mal": "mal_Mlym", "mar": "mar_Deva",
    "mni_beng": "mni_Beng", "mni": "mni_Beng", "mni_mtei": "mni_Mtei",
    "npi": "npi_Deva", "ory": "ory_Orya", "ori": "ory_Orya",
    "odi": "ory_Orya", "pan": "pan_Guru", "pun": "pan_Guru",
    "san": "san_Deva", "sat": "sat_Olck", "snd_arab": "snd_Arab",
    "snd_deva": "snd_Deva", "snd": "snd_Arab", "tam": "tam_Taml",
    "tel": "tel_Telu", "urd_arab": "urd_Arab", "urd": "urd_Arab",
    "eng": "eng_Latn",
}


def load_json_dataset(path: str) -> HFDataset:
    return load_dataset("json", data_files={"data": path}, split="data")


def build_lora_config(r: int, alpha: int, dropout: float) -> LoraConfig:
    return LoraConfig(
        task_type      = TaskType.SEQ_2_SEQ_LM,
        r              = r,
        lora_alpha     = alpha,
        lora_dropout   = dropout,
        bias           = "none",
        target_modules = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
    )


# =========================================================
# COMBINE ENG→HIN + REVERSED HIN→ENG INTO SINGLE TEMP JSON
# =========================================================

def build_combined_train_file(eng_hin_path: str, hin_eng_path: str) -> str:
    """
    Loads eng→hin HLT train JSON and hin→eng HLT train JSON.
    Reverses the hin→eng records (swaps source/target and lang codes)
    so both sets are eng→hin, then merges into a single temp JSON file.
    Returns the path to the temp file.
    """

    records = []

    # ---------------------------------------------------------
    # Load eng→hin directly
    # ---------------------------------------------------------

    print(f"  Loading eng→hin : {eng_hin_path}")

    with open(eng_hin_path, "r", encoding="utf-8") as f:
        eng_hin_data = json.load(f)

    src_sentences = eng_hin_data["source"]
    tgt_sentences = eng_hin_data["target"]

    for src, tgt in zip(src_sentences, tgt_sentences):
        records.append({
            "source_lang": "eng",
            "target_lang": "hin",
            "source":      src,
            "target":      tgt,
        })

    print(f"    Loaded {len(src_sentences)} eng→hin samples")

    # ---------------------------------------------------------
    # Load hin→eng and reverse to eng→hin
    # ---------------------------------------------------------

    print(f"  Loading hin→eng : {hin_eng_path}")

    with open(hin_eng_path, "r", encoding="utf-8") as f:
        hin_eng_data = json.load(f)

    hin_src = hin_eng_data["source"]   # original hin
    hin_tgt = hin_eng_data["target"]   # original eng

    for src, tgt in zip(hin_src, hin_tgt):
        records.append({
            "source_lang": "eng",   # swapped
            "target_lang": "hin",   # swapped
            "source":      tgt,     # original eng becomes source
            "target":      src,     # original hin becomes target
        })

    print(f"    Loaded {len(hin_src)} hin→eng samples (reversed to eng→hin)")
    print(f"  Total combined samples: {len(records)}")

    # ---------------------------------------------------------
    # Write to a named temp file (cleaned up after training)
    # ---------------------------------------------------------

    tmp = tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".json",
        delete=False,
        encoding="utf-8",
    )

    json.dump(records, tmp, ensure_ascii=False, indent=2)
    tmp.close()

    print(f"  Combined file written → {tmp.name}")

    return tmp.name


def train(args):

    # ── Detect distributed context ────────────────────────────────────────
    # torchrun sets LOCAL_RANK; fall back to 0 for single-GPU runs
    local_rank  = int(os.environ.get("LOCAL_RANK", 0))
    is_main     = local_rank == 0

    # ── Build combined train file (main process only) ─────────────────────
    # Under torchrun all ranks share the same filesystem, so we build on
    # rank-0 and broadcast the path via a barrier + env var trick.
    combined_train_path = None

    if is_main:
        print("\n[0/4] Building combined eng→hin HLT training file …")
        combined_train_path = build_combined_train_file(
            eng_hin_path = args.eng_hin_train,
            hin_eng_path = args.hin_eng_train,
        )
        # Share path with other ranks through an env var
        os.environ["_COMBINED_TRAIN_PATH"] = combined_train_path

    # Barrier: wait until rank-0 has written the file
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()

    # Non-main ranks read the path set by rank-0
    if not is_main:
        combined_train_path = os.environ.get("_COMBINED_TRAIN_PATH", "")

    # ── Resolve SPM + dict paths ──────────────────────────────────────────
    HF_REPO   = args.hf_model
    spm_path  = args.spm_model or hf_hub_download(HF_REPO, "onemtv3b_spm.model")
    dict_path = args.dict_path or hf_hub_download(HF_REPO, "fairseq_dict.json")

    # ── Tokenizer ─────────────────────────────────────────────────────────
    if is_main:
        print("\n[1/4] Loading FairseqTokenizer …")
    tokenizer = FairseqTokenizer(spm_path, dict_path)
    if is_main:
        print(f"   vocab={len(tokenizer.src_sym2id)}  "
              f"eos={tokenizer.EOS}  pad={tokenizer.PAD}")

    # ── Model + LoRA ──────────────────────────────────────────────────────
    if is_main:
        print("\n[2/4] Loading model and applying LoRA …")

    base = MBartForConditionalGeneration.from_pretrained(args.hf_model)
    base.config.decoder_start_token_id = tokenizer.EOS
    base.config.forced_bos_token_id    = None

    model = get_peft_model(base, build_lora_config(
        args.lora_r, args.lora_alpha, args.lora_dropout
    ))

    if is_main:
        model.print_trainable_parameters()

    # ── Datasets ──────────────────────────────────────────────────────────
    if is_main:
        print("\n[3/4] Loading datasets …")
        print(f"  Train : {combined_train_path}")
        print(f"  Valid : {args.valid_data}")

    train_hf = load_json_dataset(combined_train_path)
    train_ds = MultilingualDataset(train_hf, tokenizer, args.max_len)

    valid_hf = load_json_dataset(args.valid_data)
    valid_ds = MultilingualDataset(valid_hf, tokenizer, args.max_len)

    collator = DataCollatorForSeq2Seq(
        tokenizer          = tokenizer,
        model              = model,
        label_pad_token_id = -100,
        pad_to_multiple_of = 8,
    )

    # ── WandB (main process only) ──────────────────────────────────────────
    if is_main:
        print("\n[4/4] Setting up Seq2SeqTrainer …")
    os.environ["WANDB_PROJECT"]  = "Himangy"
    os.environ["WANDB_ENTITY"]   = "vishnuraj-arjunasamy-vizz"
    os.environ["WANDB_RUN_NAME"] = (
        f"onemtv3b-lora-r{args.lora_r}-lr{args.lr}-"
        f"{'fc12' if 'fc1' in build_lora_config(args.lora_r, args.lora_alpha, args.lora_dropout).target_modules else 'attn'}"
    )

    # ── Trainer arguments ─────────────────────────────────────────────────
    # Effective batch = batch_size × grad_accum × n_gpus
    # 2×A100: 32 × 4 × 2 = 256
    training_args = Seq2SeqTrainingArguments(
        output_dir                  = args.output_dir,
        num_train_epochs            = args.epochs,

        per_device_train_batch_size = args.batch_size,
        per_device_eval_batch_size  = args.batch_size,
        gradient_accumulation_steps = args.grad_accum,

        optim                       = "adamw_torch",
        learning_rate               = args.lr,
        adam_beta1                  = 0.9,
        adam_beta2                  = 0.98,
        adam_epsilon                = 1e-8,
        weight_decay                = 1e-4,

        lr_scheduler_type           = "inverse_sqrt",
        warmup_steps                = args.warmup_steps,

        # A100 40GB — bf16 hardcoded, no gradient checkpointing needed
        bf16                        = True,
        fp16                        = False,
        gradient_checkpointing      = False,

        # DDP: frozen LoRA base params are unused in backward pass
        ddp_find_unused_parameters  = False,

        # Evaluation and saving
        save_strategy               = "steps",
        save_steps                  = args.save_steps,
        eval_strategy               = "steps",
        eval_steps                  = args.save_steps,
        save_total_limit            = 10,

        load_best_model_at_end      = True,
        metric_for_best_model       = "eval_loss",
        greater_is_better           = False,

        label_smoothing_factor      = 0.1,
        predict_with_generate       = False,

        # Logging
        logging_steps               = args.log_every,
        logging_dir                 = os.path.join(args.output_dir, "logs"),
        logging_strategy            = "steps",
        logging_first_step          = True,
        log_level                   = "info",
        report_to                   = "wandb" if is_main else "none",

        dataloader_num_workers      = 2,
        dataloader_pin_memory       = True,
        remove_unused_columns       = False,

        # torchrun / DDP
        local_rank                  = local_rank,
    )

    trainer = Seq2SeqTrainer(
        model         = model,
        args          = training_args,
        train_dataset = train_ds,
        eval_dataset  = valid_ds,
        data_collator = collator,
        callbacks     = [
            EarlyStoppingCallback(early_stopping_patience=5)
        ],
    )

    # ── Resume handling ───────────────────────────────────────────────────
    resume_ckpt = None
    if args.resume == "last":
        ckpts = sorted(glob.glob(os.path.join(args.output_dir, "checkpoint-*")))
        if ckpts:
            resume_ckpt = ckpts[-1]
            if is_main:
                print(f"\nResuming from latest checkpoint: {resume_ckpt}")
        else:
            if is_main:
                print(f"\nNo checkpoints found in {args.output_dir} — starting fresh.")
    elif args.resume:
        resume_ckpt = args.resume
        if is_main:
            print(f"\nResuming from checkpoint: {resume_ckpt}")

    if resume_ckpt:
        state_path = os.path.join(resume_ckpt, "trainer_state.json")
        if os.path.exists(state_path) and is_main:
            from transformers.trainer_callback import TrainerState
            import inspect
            valid_fields = set(inspect.signature(TrainerState.__init__).parameters)
            with open(state_path, encoding="utf-8") as f:
                state_dict = json.load(f)
            unknown = set(state_dict) - valid_fields - {"self"}
            if unknown:
                print(f"  Stripping unknown TrainerState fields: {unknown}")
                for k in unknown:
                    del state_dict[k]
                with open(state_path, "w", encoding="utf-8") as f:
                    json.dump(state_dict, f, indent=2)

    # ── Train ─────────────────────────────────────────────────────────────
    if is_main:
        print(f"\nStarting training …")
        print(f"  GPUs             : {torch.cuda.device_count()}")
        print(f"  per-device batch : {args.batch_size}")
        print(f"  grad accum       : {args.grad_accum}")
        print(f"  effective batch  : {args.batch_size * args.grad_accum * max(torch.cuda.device_count(), 1)}")
        print(f"  epochs           : {args.epochs}")
        print(f"  warmup_steps     : {args.warmup_steps}")
        print(f"  early stopping   : patience=5 (eval_loss)")
        print(f"  bf16             : True  |  grad_checkpointing: False")
        print(f"  ddp_find_unused  : False")
        print()

    try:
        trainer.train(resume_from_checkpoint=resume_ckpt)
    finally:
        # Only rank-0 created the file, only rank-0 cleans it up
        if is_main and combined_train_path and os.path.exists(combined_train_path):
            os.remove(combined_train_path)
            print(f"\nCleaned up temp file: {combined_train_path}")

    if is_main:
        save_path = os.path.join(args.output_dir, "best")
        trainer.save_model(save_path)
        print(f"\nTraining complete. Adapter saved → {save_path}")


def merge(args):
    lora_dir = args.lora_dir or os.path.join(args.output_dir, "best")

    print(f"\n[1/3] Base model  : {args.hf_model}")
    base   = MBartForConditionalGeneration.from_pretrained(args.hf_model)
    print(f"[2/3] LoRA adapter: {lora_dir}")
    model  = PeftModel.from_pretrained(base, lora_dir)
    print("[3/3] Merging …")
    merged = model.merge_and_unload()
    os.makedirs(args.merged_dir, exist_ok=True)
    merged.save_pretrained(args.merged_dir)
    print(f"\nMerged model → {args.merged_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Multilingual LoRA fine-tuning for onemtv3b / bhashaverse",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    p.add_argument("--merge_only",    action="store_true",
                   help="Only merge LoRA adapter into base model, skip training")

    # Paths
    p.add_argument("--hf_model",      default="ltrciiith/bhashaverse",
                   help="HF Hub model ID or local path")
    p.add_argument("--dict_path",     default=None,
                   help="Local fairseq_dict.json (auto-downloaded if absent)")
    p.add_argument("--spm_model",     default=None,
                   help="Local onemtv3b_spm.model (auto-downloaded if absent)")

    # ── CoRIL HLT eng↔hin train files ─────────────────────────────────────
    p.add_argument("--eng_hin_train", default="./coril_formatted/eng-hin/HLT_train.json",
                   help="CoRIL eng→hin HLT train JSON")
    p.add_argument("--hin_eng_train", default="./coril_formatted/hin-eng/HLT_train.json",
                   help="CoRIL hin→eng HLT train JSON (reversed to eng→hin at runtime)")
    p.add_argument("--valid_data",    default="./coril_formatted/eng-hin/HLT_dev.json",
                   help="Validation JSON — eng→hin HLT dev set")

    p.add_argument("--output_dir",    default="./lora_out")
    p.add_argument("--lora_dir",      default=None,
                   help="LoRA adapter dir for --merge_only. Defaults to <output_dir>/best")
    p.add_argument("--merged_dir",    default="./hf_model_finetuned")

    # Training hyperparameters
    # 2×A100 40GB: effective batch = 32 × 4 × 2 = 256
    p.add_argument("--epochs",        type=int,   default=5)
    p.add_argument("--batch_size",    type=int,   default=32,
                   help="Per-GPU batch size (default 32 for A100 40GB)")
    p.add_argument("--grad_accum",    type=int,   default=4)
    p.add_argument("--max_len",       type=int,   default=256)
    p.add_argument("--lr",            type=float, default=5e-5)
    p.add_argument("--warmup_steps",  type=int,   default=5000)
    p.add_argument("--save_steps",    type=int,   default=5000,
                   help="Save and eval every N steps")
    p.add_argument("--log_every",     type=int,   default=100)

    # LoRA hyperparameters
    p.add_argument("--lora_r",        type=int,   default=64)
    p.add_argument("--lora_alpha",    type=int,   default=128)
    p.add_argument("--lora_dropout",  type=float, default=0.05)

    p.add_argument("--resume",        default=None,
                   help="Checkpoint path, or 'last' to resume from latest in output_dir")

    args = p.parse_args()

    if args.merge_only:
        merge(args)
    else:
        if not args.valid_data:
            p.error("--valid_data is required for training (early stopping needs a val set)")
        train(args)