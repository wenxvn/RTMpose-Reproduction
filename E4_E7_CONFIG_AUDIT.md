# RTMPose E4-E7 Configuration Audit

Date: 2026-08-07

This audit keeps paper claims separate from configuration evidence. The paper
text has been verified from `RTMPose 23.pdf`, and the remote configuration was
loaded and printed on 2026-08-07 with MMPose 1.3.2.

## Paper mapping

| ID | Paper location | Controlled change | Paper result |
|---|---|---|---|
| E4a | Section 3.2, Pre-training | UDP heatmap pre-training | 69.7 AP to 70.3 AP; already classified as E3 in this notebook |
| E4b | Section 3.2, Optimization Strategy | Exponential Moving Average | 70.3 AP to 70.4 AP |
| E4c | Section 3.2, Optimization Strategy | Flat cosine annealing | 70.4 AP to 70.7 AP |
| E4d | Section 3.2, Optimization Strategy | No weight decay on normalization layers and biases | No isolated number stated in the paragraph; the next section starts from 71.2 AP |
| E5 | Section 3.2, Two-stage training augmentations | Strong augmentation for 180 epochs, weak augmentation for 30 epochs | Included in the cumulative 71.2 AP baseline before module design; no isolated AP stated |
| E6a | Section 3.3, Feature dimension | Expand 1D keypoint representation to 256 dimensions | 71.2 AP to 71.4 AP |
| E6b | Section 3.3, Self-attention module | Gated Attention Unit with attention dimension s=128 | 71.4 AP to 71.9 AP |
| E7a | Section 3.4, Loss function | Softmax temperature tau=0.1 for outputs and soft labels | 71.9 AP to 72.7 AP |
| E7b | Section 3.4, Separate sigma | sigma=sqrt(Ws/16), separately for x/y bin counts | 72.7 AP to 72.8 AP |
| E7c | Section 3.4, Larger convolution kernel | Last convolution changed from 1x1 to 7x7 | 72.8 AP to 73.3 AP |

## Expected MMPose mappings

The following fields were verified from the remote final 420-epoch config.

- E4b: `EMAHook`, `ema_type=ExpMomentumEMA`, `momentum=0.0002`,
  `update_buffers=True`, `priority=49`.
- E4c: `LinearLR` warm-up for 1000 iterations followed by
  `CosineAnnealingLR(eta_min=0.0002)` over the second half. The printed
  `begin=210, end=420, T_max=210` belongs to the final 420-epoch config; use
  `105, 210, 105` for a 210-epoch ablation.
- E4d: AdamW `lr=0.004`, `weight_decay=0.05`, with
  `norm_decay_mult=0`, `bias_decay_mult=0`, and `bypass_duplicate=True`.
- E5: a strong `train_pipeline`, a weak stage-2 pipeline, and a pipeline-switch
  hook. The verified strong values are scale `[0.6, 1.4]`, rotation `80`, and
  CoarseDropout `p=1.0`. The weak values are shift `0`, scale `[0.75, 1.25]`,
  rotation `60`, and CoarseDropout `p=0.5`. The final 420-epoch config switches
  at 390; the paper 210-epoch experiment switches at 180.
- E6: `RTMCCHead` or equivalent with a 256-dimensional keypoint representation
  and `gau_cfg` with `hidden_dims=256`, `s=128`, `expansion_factor=2`, SiLU,
  zero dropout/drop-path, and no relative bias or positional encoding.
- E7a: `KLDiscretLoss(beta=10, label_softmax=True)`.
- E7b: `SimCCLabel` with separate x/y sigma values derived from bin counts. For
  input `(192, 256)` and split ratio `2`, the theoretical values are about
  `(sqrt(384/16), sqrt(512/16)) = (4.90, 5.66)`; the config contains exactly
  `sigma=(4.9, 5.66)`, `normalize=False`, and `use_dark=False`.
- E7c: `final_layer_kernel_size=7`.

## Experiment isolation

The remote E3/E4b smoke configuration inherits the trimmed SimCC baseline
optimizer (`Adam`, `lr=5e-4`). Table 7 in the paper lists the final RTMPose
training setting as `AdamW`, `lr=0.004`, flat cosine, and weight decay `0.05`.
Therefore an isolated scheduler smoke must be labelled as a controlled
configuration check. A separate optimizer reproduction is required before
claiming the complete Table 7 training recipe.

Do not put all E4-E7 changes into one ablation and call it a reproduction.
Create cumulative configurations and keep one controlled delta per run:

1. E4b = E3 + EMA.
2. E4c = E4b + flat cosine.
3. E4d = E4c + norm/bias no-decay.
4. E5 = E4d + two-stage augmentation.
5. E6a = E5 + feature dimension 256.
6. E6b = E6a + GAU.
7. E7a = E6b + temperature.
8. E7b = E7a + separate sigma.
9. E7c = E7b + 7x7 final convolution.

## Remote audit command

Run from the remote MMPose checkout without starting training:

```bash
cd /home/zxw4090/hanxiao/CiGPose/mmpose
conda activate rtmpose310
bash /path/to/audit_e4_e7.sh /home/zxw4090/hanxiao/CiGPose/mmpose
```

If the local notebook is not synchronized to the server, copy the contents of
`scripts/audit_e4_e7.sh` into the terminal and return the complete output.
