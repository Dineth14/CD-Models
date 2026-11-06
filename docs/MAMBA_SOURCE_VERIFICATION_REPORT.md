# Mamba change-detection source verification (2026-11-04)

Question: is either https://github.com/JayParanjape/M-CD or https://github.com/Buddhi19/MambaCD the source of the registry entry `mamba_cd`
("Mamba-CD") or `cd_stmamba` ("CD-STMamba")? Both repositories were inspected from read-only clones; nothing was merged with ChangeMamba or CDMamba.

## Registry entries as they stood

| Registry id | Registered title | Status |
|---|---|---|
| `mamba_cd` | "Mamba-Based Change Detection Network with Change Region-Aware Attention and Recursive Context Refinement" | SOURCE_UNVERIFIED, no URL |
| `cd_stmamba` | "CD-STMamba: Spatio-Temporal Interaction Mamba" | SOURCE_UNVERIFIED, no URL |

## Findings

| | JayParanjape/M-CD | Buddhi19/MambaCD |
|---|---|---|
| Pinned commit | `436657b797677e6ae82cd8826bb6463d47dd35a6` | HEAD `c0861590b42a63ac2baa167f19f9c99733a49ada` (2026-06-13) |
| Paper | "A Mamba-based Siamese Network for Remote Sensing Change Detection", Paranjape, de Melo, Patel; arXiv 2407.06839 (title and authors confirmed against the arXiv record; venue WACV 2025 is **not** verified: arXiv lists none) | README title "Precision Spatio-Temporal Feature Fusion for Robust Remote Sensing Change Detection", Wijenayake et al.; arXiv 2507.11523. The README also cites IEEE Xplore 11450773, which I did not verify |
| Architecture | Dual (Siamese) VMamba encoder with cross-Mamba fusion blocks (Sigma-derived) + `MambaDecoder`, 2-class logits, CE loss (`models/builder.py:EncoderDecoder`) | Extends ChangeMamba/VMamba: guided fusion blocks (`GuidedFusion.py`), a lightweight `ChangeDecoder`, `ResBlockSe.py`, IoU-aware loss. Model class `STMambaBCD` (same class name as in ChangeMamba) |
| Modules named in the registry titles | none (no change-region-aware attention, no recursive context refinement) | none |
| Uses the names "Mamba-CD" / "CD-STMamba" | no | no |
| Licence | no LICENSE file; code adapted from Sigma | no LICENSE file |
| ORBIT-Mamba (DRBI / feature transform) code | no | no (`drbi`, `feat_transform` absent) |

## Conclusions

1. **Neither repository is the registered `mamba_cd` entry.** The registered title (change-region-aware attention + recursive context refinement)
   matches neither paper and neither codebase. Similar names ("M-CD", "Mamba-CD", "MambaCD") are not evidence of identity.
2. **Neither repository is `cd_stmamba`.** The only "ST" overlap is the class name `STMambaBCD` in Buddhi19/MambaCD, which is inherited from ChangeMamba
   and is not a "CD-STMamba: Spatio-Temporal Interaction Mamba" paper. `cd_stmamba` stays SOURCE_UNVERIFIED.
3. M-CD and Buddhi19/MambaCD are two different models from different groups; neither is ChangeMamba or CDMamba (separately registered, separately sourced).

## Recommended identifiers

| Source | Identifier | Status |
|---|---|---|
| JayParanjape/M-CD | `m_cd` (already registered, adapter written, UNVERIFIED until a GPU smoke passes) | keep |
| Buddhi19/MambaCD | `precision_stf_mamba` (name taken from its README title; **not integrated**, add to the source ledger as a candidate only) | new, NOT_IMPLEMENTED |
| `mamba_cd` | unchanged | SOURCE_UNVERIFIED |
| `cd_stmamba` | unchanged | SOURCE_UNVERIFIED |

If the owner of the benchmark entry list can supply the intended paper or URL for "Mamba-CD" (possibly the unreadable `/marc-projects/hsi/mamba-cd`,
mode 700, owner buddhiw), the entry can be re-sourced; until then no approximation is substituted.
