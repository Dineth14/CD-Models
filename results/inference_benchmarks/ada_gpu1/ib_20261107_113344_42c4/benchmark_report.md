# Inference benchmark - ib_20261107_113344_42c4

* Status: **RUNNING**; protocol-compliant: **True**
* GPU: NVIDIA RTX 6000 Ada Generation `GPU-9e037b54-3de6-c5c9-5e6c-4dc6475ae67f` (49140 MiB, driver 580.178.04); host ada
* Plan: precisions ['fp32'], batch sizes [1], 3 trial(s) x 200 timed forwards after 50 warm-up, input 1x2x3x256x256 (synthetic), seed 0
* Timing: CUDA events per forward; throughput = pairs / synchronised wall-clock of the timed loop (see docs/INFERENCE_BENCHMARK_PROTOCOL.md)
* GPU telemetry sampled ~1/s during every trial; any trial in which another workload appeared during measurement is `CONTAMINATED` and excluded.

Trials recorded: 18; contaminated (excluded): 0.

## Results (median over valid trials)

| Model | Family | Mode | Params (M) | Train. (M) | GFLOPs | Batch | Prec. | Latency (ms) | P95 (ms) | Pairs/s | Peak alloc (MiB) | Peak reserved (MiB) | GPU | Checkpoint | Validity |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|
| bifa__dsifn__hist__a7e43e4b | transformer | latency | 9.87 | 9.87 | n/a | 1 | fp32 | 31.683 | 74.730 | 26.8 | 748 | 1138 | NVIDIA RTX 6000 Ada Generation | trained | PARTIAL (2/3) |
| cdmamba__dsifn__cur__9f2542ba | mamba | latency | 11.91 | 11.91 | n/a | 1 | fp32 | 21.386 | 27.263 | 45.3 | 172 | 202 | NVIDIA RTX 6000 Ada Generation | trained | PARTIAL (2/3) |
| changeformer__wildfire__hist__70298863 | transformer | latency | 29.75 | 29.75 | n/a | 1 | fp32 | 18.741 | 43.119 | 44.8 | 200 | 220 | NVIDIA RTX 6000 Ada Generation | trained | PARTIAL (2/3) |
| changemamba_small__dsifn__hist__916d7e45 | mamba | latency | 54.00 | 54.00 | n/a | 1 | fp32 | 33.445 | 39.084 | 29.1 | 386 | 442 | NVIDIA RTX 6000 Ada Generation | trained | PARTIAL (2/3) |
| edgerefnet__dsifn__cur__1dc5ee71 | cnn | latency | 46.29 | 26.22 | n/a | 1 | fp32 | 17.470 | 53.951 | 44.2 | 287 | 372 | NVIDIA RTX 6000 Ada Generation | trained | PARTIAL (2/3) |
| egafnet__dsifn__cur__31778cc3 | edge_aware | latency | 8.73 | 8.73 | n/a | 1 | fp32 | 14.724 | 19.985 | 64.3 | 164 | 236 | NVIDIA RTX 6000 Ada Generation | trained | PARTIAL (1/3) |
| egenet__dsifn__cur__252faa83 | transformer | latency | 20.70 | 13.23 | n/a | 1 | fp32 | 16.020 | 19.591 | 59.7 | 190 | 262 | NVIDIA RTX 6000 Ada Generation | trained | PARTIAL (2/3) |
| egpnet__levir_plus__cur__8d836f0d | cnn | latency | 44.67 | 44.67 | n/a | 1 | fp32 | 13.400 | 14.042 | 73.8 | 377 | 464 | NVIDIA RTX 6000 Ada Generation | trained | PARTIAL (2/3) |
| rsm_cd__dsifn__hist__20e25376 | mamba | latency | 51.95 | 51.95 | n/a | 1 | fp32 | 19.795 | 23.719 | 48.6 | 328 | 346 | NVIDIA RTX 6000 Ada Generation | trained | PARTIAL (1/3) |
| sam_mamba_hiera_base__dsifn__cur__749e31a4 | foundation | latency | 89.02 | 20.34 | n/a | 1 | fp32 | 25.894 | 31.510 | 37.3 | 522 | 578 | NVIDIA RTX 6000 Ada Generation | trained | PARTIAL (1/3) |

## Configurations without a valid result (no numbers reported)

| Model | Precision | Batch | Mode | Status | Reason |
|---|---|---:|---|---|---|
| bit_cd__levir__hist__c159ba76 | fp32 | 1 | latency | SKIPPED | checkpoint could not be loaded: RuntimeError: Error(s) in loading state_dict for BASE_Transformer:
	size mismatch for transformer_decoder.layers.0.0.fn.fn.to_q.weight: copying a param with shape torch |

## Models

Benchmarked: bifa__dsifn__hist__a7e43e4b, bit_cd__levir__hist__c159ba76, cdmamba__dsifn__cur__9f2542ba, changeformer__wildfire__hist__70298863, changemamba_small__dsifn__hist__916d7e45, edgerefnet__dsifn__cur__1dc5ee71, egafnet__dsifn__cur__31778cc3, egenet__dsifn__cur__252faa83, egpnet__levir_plus__cur__8d836f0d, rsm_cd__dsifn__hist__20e25376, sam_mamba_hiera_base__dsifn__cur__749e31a4

## Limits of this benchmark

* GPU idleness is a policy check, not a guarantee of exclusive access; see docs/GPU_IDLE_DETECTION.md.
* FLOPs are `FLOPS_UNVERIFIED` for models using custom CUDA kernels (e.g. Mamba selective scan).
* Results are valid for the GPU model, driver and software environment recorded above only.
