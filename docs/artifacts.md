# Artifact inventory

Sizes are exact bytes in the reference workspace. For one file the digest is its SHA-256. For groups, sort relative paths below `outputs/` lexicographically, concatenate each file’s lowercase SHA-256 hex followed by LF, then SHA-256 that text. Group sizes exclude filesystem overhead. The hashes identify the original inputs and do not grant access. Independently exported ZIPs can differ.

| Input | Files | Bytes | SHA-256 |
|---|---:|---:|---|
| Metadata-free SO-101 scene | 1 | 5,954,177 | `8e5b96dfb621d9fe761158aea6568ce27ad69949a596a95e36c86a24bc374b44` |
| Original SO-101 ZIP | 1 | 6,360,652 | `1ea8652bcd24fee2ee5a0db49842c79ec20aabd83ac36980cdc7090d2a6745d3` |
| Hand Landmarker | 1 | 7,819,105 | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` |
| SmolVLM configuration and tokenizer | 11 | 4,854,715 | `b73791da24c24da95f2bf9fe47d9d95e6cfa871cf631fc4aa7afd32c4f94949e` |
| Raw 84 | 84 | 563,275,242 | `3837f50062d0899fe5c494bb5ef61edbef472c1d19b8a8331098d94169de9d99` |
| Selection and validation | 65 | 517,499 | `b02500106727c280f23283f87f4a0170fb41d4584b7e1f3aeccec87cf4f672c5` |
| Combined release | 179 | 141,224,185 | `1346e5bddeb02c62eb9e0ecdc7ed13e977527b5915f5a543f069f2071473d3ae` |
| V1 training ZIP | 1 | 28,674,499 | `d23ec3e1ebf2ecb9e38df8a1f526e5d6401b4d75b475b781bffa2763264ce792` |
| Saved SDK feed | 1 | 2,465,308 | `62c3a43b148fc9e897a608374244980309b529fad1bcd99e397da2b379c8d28e` |
| Development lock | 1 | 43,332 | `47ba1c86ad307bcf0ac8d00c75708f73adeb07cac86a7536c9e0c4c81e5197d8` |
| Independent lock | 1 | 12,219 | `adb6da24cfaf194f4a7636d60f10248308b4bca4b349b3f9633bf9950aa80fe5` |
| Selection | 1 | 4,970 | `1bf6790a9668f6944de0b60e68a468dbdb67c1d640e85b1d3a3ca70b7638229c` |
| Training manifest | 1 | 1,548 | `78a60a07cc07ab7fe1e19ee400f68e2b52e76a21f65aa214549ae4702af860fa` |
| Pretrained SmolVLA weights | 1 | 906,712,520 | `7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb` |
| Frozen V2 archive | 1 | 1,100,136,462 | `fcb05c518a5e4bcce4fd2c10ec3623aa55d6229064be4e7e845965564491f32c` |

The pretrained weight digest is the pin in [src/fetch_smolvla.py](../src/fetch_smolvla.py). Archive size and digest come from the original verified upload. The archive is excluded from Git. Partial downloads are unusable. The [step-7500 manifest](v2-verified-007500.json) records hashes of native weights, processors, configuration and recovery state. Its size field covers the complete snapshot, not the compressed deployment. The model tensor digest starts with `213b4c44`. Never substitute base weights for the trained policy.

## Distribution and attribution

- All 13 SO-101 STL files match the Git blobs in [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100/tree/141aea7bcac2744d92998e30268c413202a56f96/Simulation/SO101/assets). The mesh bundle includes the [Apache 2.0 license](https://github.com/TheRobotStudio/SO-ARM100/blob/141aea7bcac2744d92998e30268c413202a56f96/LICENSE) and attribution. Mesh SHA-256 manifest: [SO101.sha256](SO101.sha256).
- The [Cyberwave catalog](https://cyberwave.com/the-robot-studio/so101) links to the hardware project. The exported scene XML has separate provenance. The sanitized copy removes the workspace manifest and replaces the environment and twin identifiers. Its physics, actuator arrays and sampled camera observations matched the original in a local Left turn fixture. The upstream XML uses different calibration and cannot be substituted unchanged.
- Download the [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) from Google using the pinned URL and digest in [FINGER](guides/FINGER.md). No model binary is bundled.
- The [SmolVLA base](https://huggingface.co/lerobot/smolvla_base) and [SmolVLM2 backbone](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) cards list Apache 2.0. Use the pinned revisions in the downloader. Before redistributing derivatives, include the [license](https://www.apache.org/licenses/LICENSE-2.0), preserve applicable notices, mark modifications and check any additional component terms. Training uses [LeRobot](https://github.com/huggingface/lerobot).
- No project-wide source license has been selected. The owner must choose one. Upstream licenses do not grant permission to publish private recordings, workspace exports or a private checkpoint.

Setup downloads the [sanitized scene](https://github.com/dinetekbot/DriveArm/releases/tag/so101-v1) and [frozen V2-7500 archive](https://github.com/dinetekbot/DriveArm/releases/tag/v2-7500). Cyberwave authorized public redistribution of the exported XML. Setup fetches the checkpoint in [33 verified pieces](V2-parts.sha256), then verifies the reassembled archive against the original SHA-256 before installation. Each release includes attribution and applicable license files. The original workspace ZIP and training data remain private.

The raw group follows the 84 allowlisted filenames under `outputs/courses` and `outputs/courses-v2`. Selection metadata includes 60 counted V2 quality JSONs, V2 curriculum and progress JSONs, the V1 dataset manifest, stress plan and autonomy trials CSV. The combined group is the complete `outputs/lerobot/combined-84` tree including label audits and LeRobot train files. Its internal `checksums.json` must hash to `52e69bfd38e4c7eb9d2215d33a81f75d78d5d7acbd8e7d4d86646515fb584c40`. A sanitized rebuild may have different metadata and must be versioned separately. Historical per-case traces, private adapter reference frames and other native milestone snapshots are not part of the reviewer bundle. Complete sizes and availability for those historical inputs are unverified.
