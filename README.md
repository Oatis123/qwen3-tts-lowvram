# qwen3-tts-lowvram

Cut [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) VRAM by more than half without changing the
voice, the weights' precision or the output: one call on a loaded
[faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts) model, or load directly
through `from_pretrained()` so offloaded weights never touch VRAM even at startup.

```python
# Option 1: load via CPU first (~1.56 GB idle / ~1.68 GB peak on 0.6B, no load-time VRAM spike)
from qwen3_tts_lowvram import from_pretrained

model = from_pretrained("Qwen/Qwen3-TTS-12Hz-0.6B-Base", max_seq_len=512, vram_cap_gb=2.2)

# Option 2: drop-in call on an already loaded FasterQwen3TTS (~1.62 GB idle / ~1.73 GB peak)
from faster_qwen3_tts import FasterQwen3TTS
from qwen3_tts_lowvram import optimize

model = FasterQwen3TTS.from_pretrained("Qwen/Qwen3-TTS-12Hz-0.6B-Base", max_seq_len=512)
optimize(model)  # before the first generation

for chunk, sr, _ in model.generate_voice_clone_streaming(
    text="Hello there.", language="English",
    ref_audio="my_voice.wav", ref_text="Exact transcript of my_voice.wav.",
):
    ...
```

## Results

Qwen3-TTS-12Hz-0.6B-Base, bf16, voice clone from a 17 s reference, streaming with `chunk_size=8`,
RTX 4060 8 GB, Windows 11, torch 2.12 + CUDA 13.0. Same seed for every row, so the audio is
directly comparable.

| config | idle VRAM | peak VRAM | RTF | first chunk | load + warmup | worst seam |
|---|---|---|---|---|---|---|
| stock faster-qwen3-tts | 3.16 GB | 3.59 GB | 0.66 | 604 ms | 23.3 s | 1.19 |
| v0.1.0 `optimize()` | 1.84 GB | 2.02 GB | 0.52 | 428 ms | 18.6 s | 1.12 |
| v0.2.0 `optimize()` (in-place) | 1.62 GB | 1.73 GB | 0.46 | 343 ms | 11.7 s | 0.75 |
| v0.2.0 `from_pretrained()` | 1.56 GB | 1.68 GB | 0.46 | 347 ms | 11.0 s | 0.76 |
| **v0.2.1 `from_pretrained()`** | **1.64 GB** | **1.74 GB** | **0.56*** | **414 ms*** | **10.7 s** | **1.72** |

*\*Measured under ~36% background GPU load (vs ~19% during v0.2.0); `torch_peak_reserved` is 1598 MiB (+8 MiB over v0.2.0 for keeping `text_projection` on GPU).*

VRAM is the whole-GPU `memory.used` delta from before the model loaded, so it includes the CUDA
context. RTF is generation time divided by audio length (lower is faster). Seam > ~3 would mean a
click at a chunk join. Reproduce with `bench/` (below).

## Changelog

| version | idle VRAM | peak VRAM | RTF | first chunk | load + warmup | changes |
|---|---|---|---|---|---|---|
| [v0.2.1](https://github.com/Oatis123/qwen3-tts-lowvram/releases/tag/v0.2.1) | 1.64 GB | 1.74 GB | 0.56* | 414 ms* | 10.7 s | Fixed voice-rasp/drift regressions from v0.2.0: encode reference voices in native GPU BF16 on cache miss before offloading back to CPU (`cpu_encode=False` default, fixes 46% `ref_codes` drift); accumulate `PredictorGraph` `embed_sum` in FP32; restore `prefill_attn` mask inside `PredictorGraph` (fixes 22/50 SDPA kernel mismatches); keep `text_projection` (12 MiB) on GPU by default (`offload_text_projection=False`) |
| [v0.2.0](https://github.com/Oatis123/qwen3-tts-lowvram/releases/tag/v0.2.0) | 1.56–1.62 GB | 1.68–1.73 GB | 0.46 | 343–347 ms | 11.0–11.7 s | CPU offload for `text_projection`, `speaker_encoder` and Mimi audio encoder (+32 MiB `_embed` leak fix); `from_pretrained()` CPU-first loader; zero-copy GQA decode (no `repeat_kv`); 1D RoPE tables; in-place `SnakeBeta`/RVQ; direct `StaticCache` prefill; shared CUDA graph pool; fused graph embedding sum + `codec_head`; `seen_mask` instead of `.unique()`; constant-window streaming decode; CPU parity tests |
| [v0.1.0](https://github.com/Oatis123/qwen3-tts-lowvram/releases/tag/v0.1.0) | 1.84 GB | 2.02 GB | 0.52 | 428 ms | 18.6 s | Initial release: `text_embedding` CPU offload, weight repack, 25-frame decode context trim, 2.5 GB VRAM cap, FastAPI server example, benchmark suite |

## What it does

1. **Text embedding to CPU (−594 MiB on 0.6B).** The talker's text embedding
   (151936 × 2048 bf16 = 593.5 MiB) is a pure row lookup used once per line and never runs inside
   the CUDA-graph decode loop. `text_projection` (12–16 MiB) stays on GPU by default to avoid
   CPU vs GPU BF16 matmul drift (pass `offload_text_projection=True` to move it too).
2. **Voice reference encoders to CPU (−156 MiB on 0.6B).** Once a voice prompt is cached,
   `speech_tokenizer.model.encoder` (107.3 MiB + 32 MiB unregistered `MimiEuclideanCodebook._embed`
   leak) and `speaker_encoder` (16.9–22.9 MiB) are idle forever. On a cache miss they temporarily
   bounce onto GPU in native BF16 so `ref_codes` and `ref_spk_embedding` stay bit-exact with stock,
   then return to CPU and clear `_embed` (also limits Mimi encoding to 16 valid quantizers and
   skips the unused encode call in `x_vector_only_mode`; pass `cpu_encode=True` to keep them off
   GPU even on a cache miss).
3. **Repack the weights / CPU-first load.** Freeing tensors leaves holes inside allocator segments
   that `torch.cuda.empty_cache()` can't return. `optimize()` re-uploads remaining GPU weights into
   tightly packed segments; `from_pretrained()` loads via CPU first so offloaded weights never
   touch VRAM at all.
4. **Trim the codec decode context + constant-window streaming.** In voice-clone mode, `ref_codes`
   is trimmed to the last 25 frames (2 s) for codec decoding while the talker prompt still uses the
   full cached reference. Streaming skips `faster-qwen3-tts`'s Phase-1 buildup (up to 57 frames)
   by using the exact `decode_upsample_rate` (1920) from chunk 0 onward, and slices only new PCM
   samples on GPU before copying to host.
5. **Zero-loss kernel & CUDA-graph patches (`_kernels.py`, `_runtime.py`).**
   - `lowvram_sdpa`: reshapes single-token GQA queries `[B, H_q, 1, D] -> [B, H_kv, groups, D]` so
     decode never materializes `repeat_kv` copies (~114 MiB/frame less KV traffic at `max_seq_len=512`).
   - Precomputed 1D RoPE tables replace 3D MRoPE expansion and 56 `apply_interleaved_rope` calls/frame.
     Stock `Qwen3TTSRMSNorm` rounding is kept by default for bit-exact parity across all 28 layers.
   - In-place `SnakeBeta` + `ResidualUnit` and pre-normalized RVQ codebooks cut 24 kHz vocoder temps.
   - Direct prefill into `TalkerGraph.static_cache` (`output_hidden_states=False`, last-token-only
     `codec_head`, no leaked `DynamicCache` held across generator yields).
   - Shared `torch.cuda.graph_pool_handle()` across `PredictorGraph` and `TalkerGraph`, 16-codebook
     embedding sum fused inside `PredictorGraph`, `codec_head` + mask `index_fill_` fused inside
     `TalkerGraph`, `O(1)` `seen_mask` instead of syncing `token_history.unique()`, precomputed
     `suppress_mask`, and compact top-k-first sampling.
6. **Per-process VRAM cap (2.5 GB default).** When the caching allocator would grow past it, it
   frees cached blocks and retries instead. This stands in for `expandable_segments`, which Windows
   doesn't have.

Each step is also available on its own: `offload_text_embedding`, `offload_voice_encoders`,
`optimize_kernels`, `repack_weights`, `trim_decode_context`, `optimize_runtime`, `set_vram_cap`.
For a long-running server, call `torch.cuda.empty_cache()` between lines so idle memory stays flat.

```python
optimize(model, decode_context=25, vram_cap_gb=2.5)   # defaults
optimize(model, vram_cap_gb=None)                     # no cap (e.g. the 1.7B model)
model = from_pretrained("Qwen/Qwen3-TTS-12Hz-0.6B-Base", max_seq_len=512, vram_cap_gb=2.2)
```

## Example server

`examples/server.py` is a FastAPI voice-clone server built around `from_pretrained()`: queued local
playback, stop with fade-out, WAV and streamed PCM.

```bash
pip install -e ".[server]"
python examples/server.py --ref-audio my_voice.wav --ref-text "Exact transcript." --port 2027
curl -X POST localhost:2027/synthesize -H "Content-Type: application/json" -d '{"text":"Hi!"}' -o out.wav
```

| Endpoint | |
|---|---|
| `GET /ping` | health check |
| `POST /play` `{"text"}` | queue a line for playback on the local audio device (`--output-device`) |
| `POST /stop` | clear the queue, fade out |
| `GET /is_playing` | `{"is_playing": bool}` |
| `POST /synthesize` `{"text"}` | WAV, 24 kHz mono 16-bit |
| `POST /synthesize_stream` `{"text"}` | raw s16le PCM, 24 kHz mono, chunk by chunk |

It listens on 127.0.0.1 by default. Use `--host 0.0.0.0` only on a trusted network, because the
server has no auth.

## Benchmark your own setup

```bash
pip install -e ".[bench]"           # add ".[bench,quant]" for --with-quant
python bench/run_all.py --ref-audio my_voice.wav --ref-text "Exact transcript."
```

Each configuration runs in its own process. You get `bench/results.md` and a listening page,
`bench/index.html`, with a blind mode.

## Things that didn't work

| tried | result |
|---|---|
| int8 weight-only (torchao) | −0.35 GB more, but slower: RTF 0.79, first chunk 639 ms (without `torch.compile`, torchao dequantizes INT8→BF16 to VRAM on every linear call: 5 B/param traffic vs 2 B/param in BF16) |
| int4 weight-only (torchao tinygemm) | 1.23 GB idle and fast, but **breaks end-of-speech detection**: some lines run on to the token limit (22.6 s for a 5 s line) when `talker.codec_head` is quantized along with the talker layers |
| fused `F.rms_norm` | drifted BF16 outputs across 28 layers (`max_diff = 7.25`) vs T5-style BF16 rounding before weight mul; kept off by default |
| shorter reference | no gain once the decode context is trimmed |
| GGUF backend (qwentts.cpp) | no Windows wheels for `qwentts-cpp-python` |

*(v0.1.0 noted no gain from moving speaker/codec encoders to CPU; v0.2.0 fixed the cause — repacking before clearing the unregistered 32 MiB `MimiEuclideanCodebook._embed` caches — reclaiming ~156 MiB.)*

int8 and int4 can be tried with `bench/bench.py --quant`. Neither is part of `optimize()`.

## Caveats

- **Pinned to faster-qwen3-tts 0.4.0** (tested with transformers 5.16.0, torch 2.12 + CUDA 13.0).
  `optimize()` / `from_pretrained()` wrap private internals (`_prepare_generation`, graph capture,
  `speech_tokenizer.model`). Re-run the bench before upgrading.
- **The 2.5 GB cap fits the 0.6B model** (v0.2.0 fits comfortably under 2.0 GB). The 1.7B model,
  longer references or a larger `max_seq_len` need a higher cap or `vram_cap_gb=None`, otherwise
  you get an OOM.
- Torch backend only, CUDA only.
- The memory savings come from how the model is built, so they carry over to other GPUs and OSes.
  Speed and latency numbers will differ. On Linux, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  is an alternative to the cap.

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). This is an independent project, not
affiliated with or endorsed by the Qwen team / Alibaba or the faster-qwen3-tts authors. No upstream
code or model weights are included. Qwen3-TTS (Apache-2.0) and faster-qwen3-tts (MIT) are installed
separately under their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

**Voice cloning:** only clone voices you have the right to use, with the speaker's consent. Don't use
generated speech to impersonate or deceive.
