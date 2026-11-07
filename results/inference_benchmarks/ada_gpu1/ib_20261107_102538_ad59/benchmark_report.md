# GPU benchmark report: ib_20261107_102538_ad59

**Label: PRELIMINARY.** Protocol: batch 1, 256x256 bi-temporal RGB pair, FP32 (TF32 off), eager, `torch.inference_mode`, CUDA-event timing, 20 warm-up / 100 timed forwards per trial; one process per measurement. One sample = one complete T1/T2 pair. Throughput = total timed pairs / total synchronised wall-clock time of the timed loops (not a mean of reciprocals). Only trained checkpoints are measured.

GPU: NVIDIA RTX 6000 Ada Generation `GPU-9e037b54-3de6-c5c9-5e6c-4dc6475ae67f`; contaminated trials excluded: 0; artifacts with valid measurements: 20 (20 architectures); artifacts without: 1.

GPU utilisation is a sampled hardware diagnostic (NVML, ~0.3 s), not an efficiency metric; rank by throughput, latency and memory.

## Architecture level

| Model | Type | Params M | FPS | Mean ms | P95 ms | Peak alloc MiB | GPU util mean % | GPU util peak % | #ckpt | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| dsamnet | cnn | 16.95 | 158.1 | 6.310 | 6.384 | 163.2 | 0.0 | 0 | 1 | PRELIMINARY |
| stanet | cnn | 16.93 | 126.7 | 7.876 | 8.400 | 596.2 | 43.8 | 90 | 1 | PRELIMINARY |
| dsifn | cnn | 50.71 | 117.2 | 8.512 | 10.479 | 358.0 | 38.8 | 91 | 1 | PRELIMINARY |
| ifnet | cnn | 50.71 | 108.3 | 9.219 | 9.769 | 358.0 | 6.8 | 51 | 1 | PRELIMINARY |
| fc_ef | cnn | 1.35 | 101.4 | 9.850 | 10.088 | 56.3 | 5.2 | 8 | 1 | PRELIMINARY |
| fc_siam_conc | cnn | 1.55 | 93.5 | 10.681 | 10.979 | 70.9 | 8.2 | 10 | 1 | PRELIMINARY |
| fc_siam_diff | cnn | 1.35 | 84.4 | 11.830 | 12.172 | 67.2 | 4.5 | 9 | 1 | PRELIMINARY |
| egpnet | edge_aware | 44.67 | 72.7 | 13.732 | 14.200 | 377.1 | 6.8 | 34 | 1 | PRELIMINARY |
| egafnet | edge_aware | 8.73 | 66.3 | 15.073 | 17.403 | 164.4 | 10.0 | 52 | 1 | PRELIMINARY |
| siam_nestedunet | cnn | 12.03 | 63.3 | 15.780 | 16.367 | 231.9 | 29.7 | 45 | 1 | PRELIMINARY |
| egenet | edge_aware | 20.70 | 61.7 | 16.216 | 17.167 | 189.9 | 59.6 | 99 | 1 | PRELIMINARY |
| edgerefnet | edge_aware|transformer | 46.29 | 57.6 | 17.353 | 20.302 | 287.5 | 31.3 | 92 | 1 | PRELIMINARY |
| changeformer | transformer | 29.75 | 50.3 | 19.851 | 23.084 | 199.7 | 33.6 | 54 | 1 | PRELIMINARY |
| rsm_cd | mamba | 51.95 | 46.7 | 21.408 | 25.952 | 327.9 | 29.1 | 70 | 1 | PRELIMINARY |
| schanger | cnn | 2.37 | 46.4 | 21.533 | 73.318 | 209.9 | 22.6 | 73 | 1 | PRELIMINARY |
| cdmamba | mamba | 11.91 | 45.2 | 22.130 | 27.481 | 172.4 | 55.5 | 91 | 1 | PRELIMINARY |
| hanet | cnn | 3.03 | 42.0 | 23.793 | 44.552 | 422.7 | 2.4 | 30 | 1 | PRELIMINARY |
| sam_mamba_hiera_base | foundation|mamba | 89.02 | 34.4 | 29.020 | 38.123 | 521.8 | 22.8 | 66 | 1 | PRELIMINARY |
| changemamba_small | mamba | 54.00 | 25.5 | 39.272 | 51.673 | 385.5 | 8.6 | 40 | 1 | PRELIMINARY |
| bifa | transformer | 9.87 | 24.9 | 40.159 | 76.034 | 747.5 | 28.6 | 58 | 1 | PRELIMINARY |

## Checkpoint level

| Checkpoint | Origin | Training dataset | Protocol | FPS | Mean ms | Peak alloc MiB | sha256 | Status |
|---|---|---|---|---:|---:|---:|---|---|
| bifa__dsifn__hist__a7e43e4b | historical | dsifn | legacy:dsifn_cd | 24.9 | 40.159 | 747.5 | `a7e43e4b4be1` | PRELIMINARY |
| cdmamba__dsifn__cur__9f2542ba | current | dsifn | orbit_v1_dsifn_3600_340_48_direct256 | 45.2 | 22.130 | 172.4 | `9f2542bac1e3` | PRELIMINARY |
| changeformer__wildfire__hist__70298863 | historical | wildfire | legacy:wildfire | 50.3 | 19.851 | 199.7 | `70298863fe34` | PRELIMINARY |
| changemamba_small__dsifn__hist__916d7e45 | historical | dsifn | legacy:dsifn_cd | 25.5 | 39.272 | 385.5 | `916d7e4599c4` | PRELIMINARY |
| dsamnet__dsifn__hist__829c4b4d | historical | dsifn | legacy:dsifn_cd | 158.1 | 6.310 | 163.2 | `829c4b4d207c` | PRELIMINARY |
| dsifn__dsifn__hist__29f99a48 | historical | dsifn | legacy:dsifn | 117.2 | 8.512 | 358.0 | `29f99a48dae7` | PRELIMINARY |
| edgerefnet__dsifn__cur__1dc5ee71 | current | dsifn | orbit_v1_dsifn_3600_340_48_direct256 | 57.6 | 17.353 | 287.5 | `1dc5ee716422` | PRELIMINARY |
| egafnet__dsifn__cur__31778cc3 | current | dsifn | orbit_v1_dsifn_3600_340_48_direct256 | 66.3 | 15.073 | 164.4 | `31778cc30df6` | PRELIMINARY |
| egenet__dsifn__cur__252faa83 | current | dsifn | orbit_v1_dsifn_3600_340_48_direct256 | 61.7 | 16.216 | 189.9 | `252faa83e4fd` | PRELIMINARY |
| egpnet__levir_plus__cur__8d836f0d | current | levir_plus | orbit_v1_levir_plus_637_348_val_only | 72.7 | 13.732 | 377.1 | `8d836f0d4779` | PRELIMINARY |
| fc_ef__dsifn__hist__5678ba74 | historical | dsifn | legacy:dsifn_cd | 101.4 | 9.850 | 56.3 | `5678ba743c3e` | PRELIMINARY |
| fc_siam_conc__dsifn__hist__b3af93c9 | historical | dsifn | legacy:dsifn_cd | 93.5 | 10.681 | 70.9 | `b3af93c964bd` | PRELIMINARY |
| fc_siam_diff__dsifn__hist__42a203ac | historical | dsifn | legacy:dsifn_cd | 84.4 | 11.830 | 67.2 | `42a203ac1613` | PRELIMINARY |
| hanet__dsifn__hist__39155f0e | historical | dsifn | legacy:dsifn_cd | 42.0 | 23.793 | 422.7 | `39155f0ea100` | PRELIMINARY |
| ifnet__dsifn__hist__707245bf | historical | dsifn | legacy:dsifn_cd | 108.3 | 9.219 | 358.0 | `707245bf39fb` | PRELIMINARY |
| rsm_cd__dsifn__hist__20e25376 | historical | dsifn | legacy:dsifn_cd | 46.7 | 21.408 | 327.9 | `20e2537618f6` | PRELIMINARY |
| sam_mamba_hiera_base__dsifn__cur__749e31a4 | current | dsifn | orbit_v1_dsifn_3600_340_48_direct256 | 34.4 | 29.020 | 521.8 | `749e31a42716` | PRELIMINARY |
| schanger__dsifn__hist__515cc38e | historical | dsifn | legacy:dsifn_cd | 46.4 | 21.533 | 209.9 | `515cc38ea6b3` | PRELIMINARY |
| siam_nestedunet__dsifn__hist__e010c909 | historical | dsifn | legacy:dsifn_cd | 63.3 | 15.780 | 231.9 | `e010c90978b8` | PRELIMINARY |
| stanet__dsifn__hist__7d007859 | historical | dsifn | legacy:dsifn_cd | 126.7 | 7.876 | 596.2 | `7d00785955c4` | PRELIMINARY |

Historical checkpoints were trained under legacy dataset protocols, not `orbit_v1`; speed numbers are comparable, their accuracy is not.

## Not measured

| Artifact | Registry model | Status | Reason |
|---|---|---|---|
| bit_cd__levir__hist__c159ba76 | bit_cd | SKIPPED | checkpoint could not be loaded: RuntimeError: Error(s) in loading state_dict for BASE_Transformer:
	size mismatch for transformer_decoder.layers.0.0.fn.fn.to_q.weight: copying a param with shape torch.Size([64, 32]) from |

## Figures

* `figures/fig1_fps.pdf` / `.png`
* `figures/fig2_latency.pdf` / `.png`
* `figures/fig3_peak_vram.pdf` / `.png`
* `figures/fig4_gpu_utilisation.pdf` / `.png`
* `figures/fig5_fps_vs_vram.pdf` / `.png`
