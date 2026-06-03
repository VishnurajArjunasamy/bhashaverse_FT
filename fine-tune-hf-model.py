#!/usr/bin/env python
# coding: utf-8
# Single GPU: CUDA_VISIBLE_DEVICES=0 python train.py
# Two GPU:    torchrun --nproc_per_node=2 train.py

import argparse
import json
import sys
import os
import glob
import torch
from datasets import load_dataset, Dataset as HFDataset
from transformers import (
    MBartForConditionalGeneration,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    EarlyStoppingCallback,
)
import wandb
from dotenv import load_dotenv
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from bhashaverse_FT.fairseq_tokenizer import FairseqTokenizer
from bhashaverse_FT.dataset_loader import MultilingualDataset
from huggingface_hub import hf_hub_download

load_dotenv()

wandb.login(key = os.getenv('WANDB_API_KEY'))

sys.argv = ['']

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
        task_type         = TaskType.SEQ_2_SEQ_LM,
        r                 = r,
        lora_alpha        = alpha,
        lora_dropout      = dropout,
        bias              = "none",
        target_modules    = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
    )


def train(args):
    has_valid = args.valid_data is not None

    # ── Resolve SPM + dict paths ───────────────────────────────────────────
    HF_REPO   = "vishnu-vizz/onemtv3b"
    spm_path  = args.spm_model or hf_hub_download(HF_REPO, "onemtv3b_spm.model")
    dict_path = args.dict_path or hf_hub_download(HF_REPO, "fairseq_dict.json")

    # ── Tokenizer ─────────────────────────────────────────────────────────
    print("\n[1/4] Loading FairseqTokenizer …")
    tokenizer = FairseqTokenizer(spm_path, dict_path)
    print(f"   vocab={len(tokenizer.src_sym2id)}  "
          f"eos={tokenizer.EOS}  pad={tokenizer.PAD}")

    # ── Model + LoRA ──────────────────────────────────────────────────────
    print("\n[2/4] Loading model and applying LoRA …")
    base = MBartForConditionalGeneration.from_pretrained(args.hf_model)
    base.config.decoder_start_token_id = tokenizer.EOS
    base.config.forced_bos_token_id    = None

    model = get_peft_model(base, build_lora_config(
        args.lora_r, args.lora_alpha, args.lora_dropout
    ))
    # model.enable_input_require_grads()
    # model.gradient_checkpointing_enable(
    #     gradient_checkpointing_kwargs={"use_reentrant": False}
    # )
    model.print_trainable_parameters()

    # ── Datasets ──────────────────────────────────────────────────────────
    print("\n[3/4] Loading datasets …")
    print(f"  Train: {args.train_data}")
    train_hf = load_json_dataset(args.train_data)
    train_ds = MultilingualDataset(train_hf, tokenizer, args.max_len)

    valid_ds = None
    if has_valid:
        print(f"  Valid: {args.valid_data}")
        valid_hf = load_json_dataset(args.valid_data)
        valid_ds = MultilingualDataset(valid_hf, tokenizer, args.max_len)
    else:
        print("  Valid: none  (training for fixed epochs, no early stopping)")

    collator = DataCollatorForSeq2Seq(
        tokenizer          = tokenizer,
        model              = model,
        label_pad_token_id = -100,
        pad_to_multiple_of = 8,
    )

    print("\n[4/4] Setting up Seq2SeqTrainer …")
    os.environ["WANDB_PROJECT"]  = "Himangy"
    os.environ["WANDB_ENTITY"]   = "vishnuraj-arjunasamy-vizz"
    os.environ["WANDB_RUN_NAME"] = f"onemtv3b-lora-r{args.lora_r}-lr{args.lr}-added-layers"

    # ── Trainer arguments ─────────────────────────────────────────────────
    # is_multi_gpu = torch.cuda.device_count() > 1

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

        bf16                        = True,
        fp16                        = False,

        # Evaluation and saving
        # eval_strategy               = "epoch" if has_valid else "no",
        # save_strategy               = "epoch",
        # save_total_limit            = 10,

        save_strategy  = "steps",
        save_steps     = 3000,
        eval_strategy  = "steps",
        eval_steps     = 3000,
        save_total_limit = 5, 

        # load_best_model_at_end      = has_valid,
        # metric_for_best_model       = "eval_loss" if has_valid else None,
        # greater_is_better           = False,

        label_smoothing_factor      = 0.1,
        predict_with_generate       = False,
        # generation_max_length       = args.max_len,

        # Logging
        logging_steps               = args.log_every,
        logging_dir                 = os.path.join(args.output_dir, "logs"),
        logging_strategy            = "steps",
        logging_first_step          = True,
        log_level                   = "info",
        report_to                   = "wandb",

        dataloader_num_workers      = 4,
        dataloader_pin_memory       = True,
        remove_unused_columns       = False,
        gradient_checkpointing      = True,
        gradient_checkpointing_kwargs  = {"use_reentrant": False},

        # **({"ddp_find_unused_parameters": False} if is_multi_gpu else {}),
    )

    callbacks = []
    # if has_valid:
    #     callbacks.append(EarlyStoppingCallback(early_stopping_patience=6))

    trainer = Seq2SeqTrainer(
        model         = model,
        args          = training_args,
        train_dataset = train_ds,
        eval_dataset  = valid_ds,
        data_collator = collator,
        # callbacks     = callbacks,
    )

    resume_ckpt = None
    if args.resume == "last":
        ckpts = sorted(glob.glob(os.path.join(args.output_dir, "checkpoint-*")))
        if ckpts:
            resume_ckpt = ckpts[-1]
            print(f"\nResuming from latest checkpoint: {resume_ckpt}")
        else:
            print(f"\nNo checkpoints found in {args.output_dir} — starting fresh.")
    elif args.resume:
        resume_ckpt = args.resume
        print(f"\nResuming from checkpoint: {resume_ckpt}")

    if resume_ckpt:
        state_path = os.path.join(resume_ckpt, "trainer_state.json")
        if os.path.exists(state_path):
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
    print("\nStarting training …\n")
    trainer.train(resume_from_checkpoint=resume_ckpt)

    save_path = os.path.join(args.output_dir, "best")
    trainer.save_model(save_path)
    print(f"\nTraining complete. Adapter saved → {save_path}")


def merge(args):
    print(f"\n[1/3] Base model  : {args.hf_model}")
    base   = MBartForConditionalGeneration.from_pretrained(args.hf_model)
    print(f"[2/3] LoRA adapter: {args.lora_dir}")
    model  = PeftModel.from_pretrained(base, args.lora_dir)
    print("[3/3] Merging …")
    merged = model.merge_and_unload()
    os.makedirs(args.merged_dir, exist_ok=True)
    merged.save_pretrained(args.merged_dir)
    print(f"\nMerged model → {args.merged_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Multilingual LoRA fine-tuning for onemtv3b",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    p.add_argument("--merge_only",   action="store_true")

    # Paths
    p.add_argument("--hf_model",     default="vishnu-vizz/onemtv3b")
    p.add_argument("--dict_path",    default=None)
    p.add_argument("--spm_model",    default=None)
    p.add_argument("--train_data",   default="../../data_preprocess/himangy-preprocessed/train.jsonl")
    p.add_argument("--valid_data",   default="../../data_preprocess/himangy-preprocessed/val.jsonl")
    p.add_argument("--output_dir",   default="./lora_out_apr6")
    p.add_argument("--lora_dir",     default="./lora_out_apr6/best")
    p.add_argument("--merged_dir",   default="./hf_model_finetuned")

    # Training hyperparameters
    p.add_argument("--epochs",       type=int,   default=3)
    p.add_argument("--batch_size",   type=int,   default=16,
                   help="Per-GPU batch size.")
    p.add_argument("--grad_accum",   type=int,   default=4,
                   help="Effective batch = batch_size × grad_accum × n_gpus")
    p.add_argument("--max_len",      type=int,   default=256)
    p.add_argument("--lr",           type=float, default=5e-5) 
    p.add_argument("--warmup_steps", type=int,   default=5000)
    p.add_argument("--log_every",    type=int,   default=100)

    # LoRA hyperparameters
    p.add_argument("--lora_r",       type=int,   default=64)
    p.add_argument("--lora_alpha",   type=int,   default=128)
    p.add_argument("--lora_dropout", type=float, default=0.05)

    p.add_argument("--resume",       default=None,
                   help="Checkpoint dir, or 'last' for latest in output_dir.")

    args = p.parse_args()

    merge(args)

    if args.merge_only:
        merge(args)
    else:
        if not args.train_data:
            p.error("--train_data is required (or use --merge_only)")
        # train(args)