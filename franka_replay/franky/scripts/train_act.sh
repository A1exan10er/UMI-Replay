lerobot-train \
    --dataset.repo_id=lerobot_dataset \
    --dataset.root=/home/ubuntu/.cache/huggingface/lerobot/pick_banana_hf_strict_lerobot \
    --policy.type=act \
    --policy.push_to_hub=false \

lerobot-train \
    --dataset.repo_id=sparklexfantasy/lerobot_banana \
    --dataset.root=/home/ubuntu/.cache/huggingface/lerobot/pick_banana_hf_strict_lerobot \
    --policy.type=act \
    --output_dir=./outputs/banana_$(date +%Y%m%d_%H%M%S)_act \
    --job_name=banana_$(date +%Y%m%d_%H%M%S)_act \
    --wandb.enable=true \
    --steps=10000 \
    --policy.device=cuda \
    --batch_size=32 \
    --policy.push_to_hub=false \
    --log_freq=10 \
    --save_freq=5000 \
    --eval_freq=1000

lerobot-train \
  --dataset.repo_id=pick_banana \
  --dataset.root=/home/ubuntu/.cache/huggingface/lerobot/pick_banana_hf_strict_lerobot \
  --policy.type=diffusion \
  --output_dir=./outputs/banana_$(date +%Y%m%d_%H%M%S)_dp \
  --batch_size=16 \
  --steps=80000 \
  --job_name=banana_$(date +%Y%m%d_%H%M%S)_dp \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --wandb.enable=true