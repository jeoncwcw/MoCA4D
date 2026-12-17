# Checkpoints

Run commands from the [repository root](../README.md). The local layout is

```text
ckpts/
├── ema_18535.pt          observation, after real-data adaptation
├── ema_05000.pt          motion, after real-data adaptation
└── da3/
    ├── config.json
    ├── model.safetensors
    └── da3-upstream.zip
```

## MoCA4D

Run `moca4d weights fetch` to retrieve the two [MoCA4D checkpoints](https://huggingface.co/jeoncwcw/MoCA4D/tree/5c39a09648b5ed96448ce47ddd56aa8102b8a56c) under the [MIT License](https://huggingface.co/jeoncwcw/MoCA4D/blob/5c39a09648b5ed96448ce47ddd56aa8102b8a56c/LICENSE). Both files are PyTorch EMA state dictionaries. The download checks each SHA-256 digest before installing the file. Existing files are verified in place, so a mismatch stops the command without overwriting local work.

For an offline installation, copy both files to `ckpts/` and run

```bash
moca4d weights verify
```

| Branch | File | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| Observation | `ema_18535.pt` | 227,224,895 | `400df8f2c794fdcc4be29befcd7b5a863c35956ee5961d04b61199e145596be7` |
| Motion | `ema_05000.pt` | 140,841,169 | `af768466d3be42f3b4cf3ac54ea2e6e9d269fb70e6082fdf8e94ef558ea9dfed` |

Both filters use the same trained parameters. Star and Dynamic KF + size differ in how the tracker combines estimates over time. The motion branch conditions on each tracker's own state.

Use `--observation PATH` and `--motion PATH` to run your own trained branches. Only use files from a trusted source. Model loading uses `weights_only=True` and strict key matching. The verification command checks the two reference files, so a new training run will produce different hashes.

## Frozen encoder

```bash
moca4d weights encoder
moca4d weights verify --encoder
```

The first command fetches about 1.67 GB from two public sources, checks SHA-256 digests and only moves complete files into place. A repeat run verifies the existing files. No data leaves the machine during inference.

- The [DA3-Large-1.1 snapshot](https://huggingface.co/depth-anything/DA3-LARGE-1.1/tree/0e109ae307c5982f319a67cf6f9f99ccdc0ec97c) supplies `config.json` and `model.safetensors`.
- The [Depth Anything 3 source](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4) supplies the DinoV2 implementation. The loader imports from the verified ZIP directly. For a manual installation, put this revision's `src` on `PYTHONPATH` and omit the ZIP. In that case, check the encoder files against [the recorded digests](../moca4d/weights.py) manually.
- To stage a machine without internet, run the two commands on a connected machine and copy the directory. The verifier works offline. For a nonstandard location use `moca4d weights --root /path/to/ckpts verify --encoder` and pass the corresponding paths to the model commands.

The DA3 model is frozen. The feature reader uses the second 1,024 channels of the concatenated patch tokens at blocks 12, 16, 20 and 24. No DA3 depth map is required to run the tracker.
