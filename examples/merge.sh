python -m gtnm.utils merge \
    --kwargs \
        ckpt="outputs/qwen2.5-7b/checkpoint-2000" \
        save_path="2of4_models/qwen2.5-7b" \
        N=2 \
        M=4
