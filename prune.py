from dataclasses import dataclass
from trl import SFTConfig, SFTTrainer, TrlParser
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
from datasets import load_dataset

from susi import NAME_TO_NM_MAKER
from susi.callbacks import AnnealingCallback


@dataclass
class DataArguments:
    dataset_name: str = None
    dataset_config_name: str = None
    train_files: str = None
    streaming: bool = True


@dataclass
class ModelArguments:
    model_name_or_path: str = None
    dtype: str = "auto"
    attn_implementation: str = "flash_attention_2"
    
    # N:M settings
    N: int = 2
    M: int = 4
    hard: bool = False
    init_std: float = 1e-2
    eps: float = 1e-6
    tau_init: float = 1.0
    tau_end: float = 0.05
    lambda_init: float = 1.0
    lambda_end: float = 0.002
    

@dataclass
class TrainingArguments(SFTConfig):
    annealing_steps: int = 1500
    

def main():
    parser = TrlParser([TrainingArguments, ModelArguments, DataArguments])
    training_args, model_args, data_args = parser.parse_args_into_dataclasses()
    training_args.accelerator_config.dispatch_batches = False
    set_seed(training_args.seed)
    
    train_dataset = load_dataset(
        path=data_args.dataset_name,
        name=data_args.dataset_config_name,
        data_files=data_args.train_files,
        streaming=data_args.streaming,
        split="train"
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        dtype=model_args.dtype,
        attn_implementation=model_args.attn_implementation
    )
    make_nm_func_ = NAME_TO_NM_MAKER[model.config.model_type] 
    model = make_nm_func_(
        model=model,
        N=model_args.N,
        M=model_args.M,
        freeze_model=True,
        hard=model_args.hard,
        init_std=model_args.init_std,
        eps=model_args.eps,
        tau=model_args.tau_init,
        lambd=model_args.lambda_init
    )
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, use_fast=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer, 
        callbacks=[
            AnnealingCallback(
                lambda_init=model_args.lambda_init,
                lambda_end=model_args.lambda_end,
                tau_init=model_args.tau_init,
                tau_end=model_args.tau_end,
                num_steps=training_args.annealing_steps
            )
        ]
    )
        
    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint 
    trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model(training_args.output_dir)
    

if __name__ == "__main__":
    main()
