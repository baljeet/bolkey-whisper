"""
LoRA fine-tuning script for whisper-small on Punjabi (Common Voice).

Designed to run on Kaggle P100 or Colab T4.
Prerequisites:
  1. pip install -r train/training-requirements.txt
  2. python -m train.preprocess_features --kathbath-hf-limit 5000  (produces data/combined_pa_features_cached/)
  3. python -m train.finetune_whisper

Produces: ./whisper-small-pa-lora/  (PEFT adapter checkpoint)
Load for inference: PeftModel.from_pretrained(base_model, OUTPUT_DIR).merge_and_unload()
"""

import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Union

# ---------------------------------------------------------------------------
# Constants (pure Python — module importable without training deps)
# ---------------------------------------------------------------------------

MODEL_NAME = "openai/whisper-small"
LANGUAGE = "Panjabi"      # Whisper internal name for <|pa|> token — NOT "Punjabi"
TASK = "transcribe"
# Prefer combined CV+Kathbath features; fall back to CV-only
FEATURES_PATH = (
    "data/combined_pa_features_cached"
    if os.path.exists("data/combined_pa_features_cached")
    else "data/cv_pa_features_cached"
)
OUTPUT_DIR = "./whisper-small-pa-lora"


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------

def main():
    # Heavy training imports deferred inside main() so module is importable
    # without training deps in the local dev environment (training-requirements.txt
    # only installed on Kaggle/Colab).
    import numpy as np
    import torch
    from datasets import load_from_disk
    from transformers import (
        WhisperForConditionalGeneration,
        WhisperProcessor,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        EarlyStoppingCallback,
    )
    from peft import LoraConfig, TaskType, get_peft_model
    import evaluate

    # ------------------------------------------------------------------
    # DataCollator — defined inside main() so it can reference torch
    # after the deferred import above.
    # ------------------------------------------------------------------

    @dataclass
    class DataCollatorSpeechSeq2SeqWithPadding:
        processor: Any
        decoder_start_token_id: int

        def __call__(
            self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
        ) -> Dict[str, torch.Tensor]:
            input_features = [{"input_features": f["input_features"]} for f in features]
            batch = self.processor.feature_extractor.pad(
                input_features, return_tensors="pt"
            )

            label_features = [{"input_ids": f["labels"]} for f in features]
            labels_batch = self.processor.tokenizer.pad(
                label_features, return_tensors="pt"
            )

            # Replace padding token id's of labels with -100 so loss ignores them
            labels = labels_batch["input_ids"].masked_fill(
                labels_batch.attention_mask.ne(1), -100
            )

            # Remove the BOS token from labels if it was prepended by the tokenizer
            if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
                labels = labels[:, 1:]

            batch["labels"] = labels
            return batch

    # ------------------------------------------------------------------
    # 1. Startup check — ensure feature cache exists
    # ------------------------------------------------------------------
    if not os.path.exists(FEATURES_PATH):
        print(
            f"ERROR: {FEATURES_PATH} not found.\n"
            "Run: python -m train.preprocess_features"
        )
        sys.exit(1)

    # ------------------------------------------------------------------
    # 2. Load cached dataset
    # ------------------------------------------------------------------
    print(f"Loading cached features from {FEATURES_PATH} ...")
    dataset = load_from_disk(FEATURES_PATH)
    print(f"Dataset splits: {dataset}")

    # ------------------------------------------------------------------
    # 3. Load processor
    # ------------------------------------------------------------------
    print(f"Loading processor ({MODEL_NAME}, language={LANGUAGE}) ...")
    processor = WhisperProcessor.from_pretrained(MODEL_NAME, language=LANGUAGE, task=TASK)

    # ------------------------------------------------------------------
    # 4. Load model and configure for LoRA + gradient checkpointing
    # CRITICAL ORDER: use_cache=False → enable_input_require_grads → get_peft_model
    # ------------------------------------------------------------------
    print(f"Loading model ({MODEL_NAME}) ...")
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)

    # Must set BEFORE enable_input_require_grads and BEFORE get_peft_model
    model.config.use_cache = False

    # Required for gradient_checkpointing=True with LoRA — prevents RuntimeError
    model.enable_input_require_grads()

    # ------------------------------------------------------------------
    # 5. Set language tokens in BOTH model.config AND model.generation_config
    # They are separate objects; setting only one causes generation mismatches
    # ------------------------------------------------------------------
    # Set generation params ONLY on generation_config (not model.config — deprecated in Transformers 4.41+)
    forced_ids = processor.tokenizer.get_decoder_prompt_ids(language=LANGUAGE, task=TASK)
    model.generation_config.forced_decoder_ids = forced_ids
    model.generation_config.suppress_tokens = []

    # ------------------------------------------------------------------
    # 6. Apply LoRA — target q_proj and v_proj across ALL layers
    # Covers: encoder self-attention, decoder self-attention, decoder cross-attention
    # ------------------------------------------------------------------
    lora_config = LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.SEQ_2_SEQ_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ------------------------------------------------------------------
    # 7. WER metric and compute_metrics callback
    # ------------------------------------------------------------------
    wer_metric = evaluate.load("wer")

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        wer = wer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer}

    # ------------------------------------------------------------------
    # 8. DataCollator
    # ------------------------------------------------------------------
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    # ------------------------------------------------------------------
    # 9. Training arguments — calibrated for 808 examples on P100/T4
    # ------------------------------------------------------------------
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,        # effective batch size 16
        learning_rate=1e-4,
        warmup_steps=200,                     # ~5% of 1500 steps; longer warmup for larger dataset
        max_steps=1500,                       # ~4 epochs over ~5800 combined examples; EarlyStopping cuts it
        gradient_checkpointing=True,
        fp16=True,
        eval_strategy="steps",                # NOT "evaluation_strategy" — deprecated in Transformers 4.41+
        per_device_eval_batch_size=8,
        predict_with_generate=True,
        generation_max_length=225,
        save_steps=100,
        eval_steps=100,
        logging_steps=25,
        report_to=["tensorboard"],
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        save_total_limit=2,                   # Kaggle disk constraint
        remove_unused_columns=False,          # REQUIRED for PEFT — do not remove
        label_names=["labels"],               # REQUIRED for PEFT loss computation
    )

    # ------------------------------------------------------------------
    # 10. Trainer
    # ------------------------------------------------------------------
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,   # NOT tokenizer= (deprecated in Transformers 4.40+)
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    # ------------------------------------------------------------------
    # 11. Train and save adapter
    # ------------------------------------------------------------------
    print("\nStarting training ...")
    trainer.train()

    model.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)

    print(f"\nTraining complete. Adapter saved to {OUTPUT_DIR}")
    print(
        "Load for inference with: "
        "PeftModel.from_pretrained(base_model, OUTPUT_DIR).merge_and_unload()"
    )


if __name__ == "__main__":
    main()
