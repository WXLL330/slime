# OpenBMB MiniCPM5-15B-A2.5B. Layer 0 is dense, layers 1..27 use MoE.
MODEL_ARGS=(
    --num-layers 28 --hidden-size 2048 --ffn-hidden-size 8192
    --disable-bias-linear --normalization RMSNorm --norm-epsilon 1e-6 --swiglu
    --group-query-attention --num-attention-heads 32 --num-query-groups 2 --kv-channels 128
    --attention-output-gate --position-embedding-type rope --rotary-percent 1.0 --rotary-base 5000000
    --max-position-embeddings 524288
    --untie-embeddings-and-output-weights --vocab-size 130560
    --moe-layer-freq '[0]*1+[1]*27' --num-experts 160
    --moe-ffn-hidden-size 512 --moe-shared-expert-intermediate-size 512
    --moe-router-score-function sigmoid --moe-router-topk 16 --moe-router-topk-scaling-factor 3.66
    --moe-router-enable-expert-bias --moe-router-bias-update-rate 0 --moe-router-dtype fp32
    --moe-token-dispatcher-type alltoall --moe-grouped-gemm --moe-permute-fusion
    --moe-aux-loss-coeff 0
)
