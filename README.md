# Reservoir of Importance: Learning Semi-Structured Sparsity with Differentiable Subset Sampling

🔗  [EMNLP 2026 Paper](http://arxiv.org/abs/2608.23048)

## Usage
Example bash scripts are placed under the [examples](examples/) directory.

Tested within the Huggingface TRL Docker container (explore images [here](https://hub.docker.com/r/huggingface/trl)).

I.e. Prune Qwen2.5-7B on 4 GPUs
```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3

IFS=',' read -r -a GPU_ARRAY <<< "$CUDA_VISIBLE_DEVICES"
NPROC=${#GPU_ARRAY[@]}

accelerate launch \
    --config_file configs/fsdp2.yaml \
    --num_processes $NPROC \
    prune.py \
    --model_name_or_path Qwen/Qwen2.5-7B \
    --N 2 \
    --M 4 \
    --dtype bfloat16 \
    --bf16 true \
    --attn_implementation flash_attention_2 \
    --dataset_name parquet \
    --train_files "data/*.parquet" \
    --optim adamw_torch_fused \
    --learning_rate 1e-3 \
    --warmup_steps 0 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --weight_decay 0.05 \
    --tau_init 1.0 \
    --tau_end 0.05 \
    --lambda_init 1.0 \
    --lambda_end 0.002 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 16 \
    --dataset_text_field text \
    --max_length 4096 \
    --report_to tensorboard \
    --packing true \
    --logging_steps 1 \
    --max_steps 2000 \
    --output_dir outputs/qwen2.5-7b \
    --save_strategy steps \
    --save_steps 500 \
    --save_total_limit 2 \
    --seed 59 \
    --data_seed 59 \
    --gradient_checkpointing false
```


Merge masks into model weights from a checkpoint
```bash
python -m gtnm.utils merge \
    --kwargs \
        ckpt="outputs/qwen2.5-7b/checkpoint-2000" \
        save_path="2of4_models/qwen2.5-7b" \
        N=2 \
        M=4
```


Evaluate the sparse model on downstream tasks
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
torchrun --nproc-per-node=4 --no-python lm_eval \
    --model hf \
    --model_args pretrained=2of4_models/qwen2.5-7b \
    --tasks wikitext,hellaswag,race,piqa,arc_easy,arc_challenge,sciq,boolq \
    --batch_size auto \
    --output_path results
```
