"""Cut Qwen3-TTS VRAM and GPU load without touching the voice or the weights' precision.

Works on a loaded ``faster_qwen3_tts.FasterQwen3TTS`` (torch backend), before its first
generation (CUDA graphs are captured on the first call)::

    from faster_qwen3_tts import FasterQwen3TTS
    from qwen3_tts_lowvram import optimize

    model = FasterQwen3TTS.from_pretrained("Qwen/Qwen3-TTS-12Hz-0.6B-Base", max_seq_len=512)
    optimize(model)

Or load directly through ``qwen3_tts_lowvram.from_pretrained(...)`` so the ~730 MiB of
CPU-offloaded prompt/reference weights never touch GPU VRAM even during model loading.

Relies on faster-qwen3-tts internals (tested with 0.4.0): re-run the bench after upgrading.
"""
from __future__ import annotations

import types
from typing import Optional, Union

import librosa
import torch

from ._kernels import optimize_kernels
from ._runtime import optimize_runtime

__all__ = [
    "CpuEmbedding",
    "CpuModule",
    "offload_text_embedding",
    "offload_voice_encoders",
    "optimize_kernels",
    "optimize_runtime",
    "repack_weights",
    "trim_decode_context",
    "set_vram_cap",
    "optimize",
    "from_pretrained",
]
__version__ = "0.2.1"


class CpuEmbedding(torch.nn.Module):
    """Embedding table kept in RAM: rows are looked up on CPU, only the few result vectors
    are shipped to the target device."""

    def __init__(self, emb: torch.nn.Embedding, device: torch.device | str):
        super().__init__()
        self.emb = emb.to("cpu")
        self.device = device

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        out = self.emb(ids.to("cpu"))
        if str(self.device) == "cpu":
            return out
        return out.to(self.device, non_blocking=True)


class CpuModule(torch.nn.Module):
    """Generic module kept in RAM that runs on CPU and transfers only its output to ``device``."""

    def __init__(
        self,
        mod: torch.nn.Module,
        device: torch.device | str,
        *,
        compute_dtype: Optional[torch.dtype] = None,
        out_dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        self.mod = mod.to("cpu")
        if compute_dtype is not None:
            self.mod = self.mod.to(compute_dtype)
        self.compute_dtype = compute_dtype
        self.out_dtype = out_dtype
        self.device = device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_cpu = x.to("cpu")
        if self.compute_dtype is not None and x_cpu.is_floating_point():
            x_cpu = x_cpu.to(self.compute_dtype)
        out = self.mod(x_cpu)
        if self.out_dtype is not None and out.is_floating_point():
            out = out.to(self.out_dtype)
        if str(self.device) == "cpu":
            return out
        return out.to(self.device, non_blocking=True)


def _inner(model):
    return model.model.model  # Qwen3TTSForConditionalGeneration


def _clear_mimi_embed_caches(encoder: torch.nn.Module) -> None:
    """Clear unregistered ``MimiEuclideanCodebook._embed`` tensors (+32 MiB hidden GPU leak)."""
    for sub in encoder.modules():
        if getattr(sub, "_embed", None) is not None:
            sub._embed = None


def offload_text_embedding(model, *, include_projection: bool = False) -> None:
    """Move the talker's text embedding (593.5 MiB) — and optionally ``text_projection``
    (12-16 MiB) — to CPU.

    ``text_embedding`` is a pure row lookup, so keeping it on CPU is bit-exact.
    ``include_projection`` defaults to ``False`` because CPU vs GPU BF16 matmul rounding
    in ``text_projection`` slightly drifts the talker prompt embeddings."""
    talker = _inner(model).talker
    talker_model = talker.model
    emb_target = "cpu" if include_projection else model.device

    if not isinstance(talker_model.text_embedding, CpuEmbedding):
        talker_model.text_embedding = CpuEmbedding(talker_model.text_embedding, emb_target)
    else:
        talker_model.text_embedding.device = emb_target

    if include_projection and not isinstance(talker.text_projection, CpuModule):
        talker.text_projection = CpuModule(talker.text_projection, model.device)


def offload_voice_encoders(model, *, cpu_encode: bool = False) -> None:
    """Move reference-only encoders (``speech_tokenizer.model.encoder`` + ``speaker_encoder``) to CPU.

    Voice-clone references are encoded once and cached in ``_voice_prompt_cache``. Keeping the
    Mimi audio encoder (107.3 MiB + 32.0 MiB ``_embed`` cache = 139.3 MiB) and ECAPA-TDNN
    speaker encoder (16.9-22.9 MiB) on CPU permanently saves ~156-162 MiB of VRAM.

    By default (``cpu_encode=False``), cache misses temporarily bounce the encoder onto GPU in
    native BF16 so ``ref_codes`` and ``ref_spk_embedding`` stay bit-exact with stock
    ``faster-qwen3-tts``, then immediately return it to CPU and clear Mimi's ``_embed`` caches.
    Pass ``cpu_encode=True`` only if encoders must never touch VRAM even on a cache miss."""
    inner = _inner(model)

    if getattr(inner, "speaker_encoder", None) is not None and not getattr(inner, "_lowvram_spk_offloaded", False):
        if cpu_encode:
            if not isinstance(inner.speaker_encoder, CpuModule):
                inner.speaker_encoder = CpuModule(
                    inner.speaker_encoder,
                    model.device,
                    compute_dtype=torch.float32,
                    out_dtype=model.dtype,
                )
        else:
            spk_mod = inner.speaker_encoder
            spk_mod.to("cpu")
            inner._cpu_speaker_encoder = spk_mod
            orig_extract_spk = inner.extract_speaker_embedding

            def extract_spk_exact(self, audio, sr):
                self.speaker_encoder = self._cpu_speaker_encoder.to(self.device)
                try:
                    return orig_extract_spk(audio=audio, sr=sr)
                finally:
                    self._cpu_speaker_encoder.to("cpu")
                    self.speaker_encoder = None
                    if torch.cuda.is_available() and str(self.device).startswith("cuda"):
                        torch.cuda.empty_cache()

            inner.speaker_encoder = None
            inner.extract_speaker_embedding = types.MethodType(extract_spk_exact, inner)
        inner._lowvram_spk_offloaded = True

    st = getattr(inner, "speech_tokenizer", None)
    if st is not None and getattr(st, "model", None) is not None:
        st_model = st.model
        encoder = getattr(st_model, "encoder", None)
        if encoder is not None and not getattr(st, "_lowvram_encoder_offloaded", False):
            _clear_mimi_embed_caches(encoder)
            # Detach from st_model._modules so st_model.device and st_model.dtype stay anchored
            # to the CUDA BF16 decoder.
            if cpu_encode:
                encoder.to(device="cpu", dtype=torch.float32)
            else:
                encoder.to(device="cpu")
            _clear_mimi_embed_caches(encoder)
            st._cpu_encoder = encoder
            st_model.encoder = None

            orig_encode = st.encode

            def encode_offloaded(self, audios, sr: Optional[int] = None, return_dict: bool = True):
                if self.model.get_model_type() != "qwen3_tts_tokenizer_12hz":
                    return orig_encode(audios, sr=sr, return_dict=return_dict)

                wavs = self._normalize_audio_inputs(audios, sr=sr)
                inputs = self.feature_extractor(
                    raw_audio=wavs,
                    sampling_rate=int(self.feature_extractor.sampling_rate),
                    return_tensors="pt",
                )
                valid_q = int(self.model.encoder_valid_num_quantizers)
                down_rate = int(self.model.encode_downsample_rate)

                if cpu_encode:
                    input_values = inputs["input_values"].squeeze(1).to(device="cpu", dtype=torch.float32)
                    padding_mask = inputs["padding_mask"].squeeze(1).to(device="cpu")
                    with torch.inference_mode():
                        encoded_frames = self._cpu_encoder.encode(
                            input_values=input_values.unsqueeze(1),
                            num_quantizers=valid_q,
                            return_dict=True,
                        )
                        raw_codes = encoded_frames.audio_codes[:, :valid_q]
                        audio_codes = [
                            code[..., : -(-int(mask.sum().item()) // down_rate)].transpose(0, 1).to(self.device)
                            for code, mask in zip(raw_codes, padding_mask)
                        ]
                    _clear_mimi_embed_caches(self._cpu_encoder)
                else:
                    input_values = inputs["input_values"].squeeze(1).to(device=self.device, dtype=self.model.dtype)
                    padding_mask = inputs["padding_mask"].squeeze(1).to(device=self.device)
                    self._cpu_encoder.to(device=self.device)
                    try:
                        with torch.inference_mode():
                            encoded_frames = self._cpu_encoder.encode(
                                input_values=input_values.unsqueeze(1),
                                num_quantizers=valid_q,
                                return_dict=True,
                            )
                            raw_codes = encoded_frames.audio_codes[:, :valid_q]
                            audio_codes = [
                                code[..., : -(-int(mask.sum().item()) // down_rate)].transpose(0, 1)
                                for code, mask in zip(raw_codes, padding_mask)
                            ]
                    finally:
                        _clear_mimi_embed_caches(self._cpu_encoder)
                        self._cpu_encoder.to(device="cpu")
                        if torch.cuda.is_available() and str(self.device).startswith("cuda"):
                            torch.cuda.empty_cache()

                if not return_dict:
                    return (audio_codes,)
                from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
                    Qwen3TTSTokenizerV2EncoderOutput,
                )
                return Qwen3TTSTokenizerV2EncoderOutput(audio_codes=audio_codes)

            st.encode = types.MethodType(encode_offloaded, st)
            st._lowvram_encoder_offloaded = True

    # Fix upstream bug where create_voice_clone_prompt runs speech_tokenizer.encode even when x_vector_only_mode=True.
    qwen_wrapper = model.model
    if not getattr(qwen_wrapper, "_lowvram_vcp_patched", False):
        orig_create_vcp = qwen_wrapper.create_voice_clone_prompt

        @torch.inference_mode()
        def create_vcp_smart(self, ref_audio, ref_text=None, x_vector_only_mode=False):
            is_all_xvec = (
                all(x_vector_only_mode) if isinstance(x_vector_only_mode, list) else bool(x_vector_only_mode)
            )
            if not is_all_xvec or self.model.tts_model_type != "base":
                return orig_create_vcp(ref_audio=ref_audio, ref_text=ref_text, x_vector_only_mode=x_vector_only_mode)

            from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem

            ref_audio_list = self._ensure_list(ref_audio)
            normalized = self._normalize_audio_inputs(ref_audio_list)
            target_sr = self.model.speaker_encoder_sample_rate
            items = []
            for wav, sr in normalized:
                wav_rs = (
                    librosa.resample(y=wav.astype("float32"), orig_sr=int(sr), target_sr=target_sr)
                    if int(sr) != target_sr
                    else wav
                )
                spk_emb = self.model.extract_speaker_embedding(audio=wav_rs, sr=target_sr)
                items.append(
                    VoiceClonePromptItem(
                        ref_code=None,
                        ref_spk_embedding=spk_emb,
                        x_vector_only_mode=True,
                        icl_mode=False,
                        ref_text=None,
                    )
                )
            return items

        qwen_wrapper.create_voice_clone_prompt = types.MethodType(create_vcp_smart, qwen_wrapper)
        qwen_wrapper._lowvram_vcp_patched = True


def repack_weights(model) -> None:
    """Re-upload every remaining GPU weight into fresh, tightly packed allocator segments.

    Freeing tensors (e.g. offloaded embeddings and encoders) leaves holes inside segments that
    other weights still pin, so ``empty_cache`` can't return them. Must run BEFORE CUDA graphs
    are captured (graph nodes bind raw tensor addresses)."""
    if getattr(model, "_warmed_up", False):
        raise RuntimeError("repack_weights() must be called before the first generation / warmup().")

    inner = _inner(model)
    modules = [inner]
    if getattr(inner, "speech_tokenizer", None) is not None:
        modules.append(inner.speech_tokenizer.model)

    tensors = {id(t): t for m in modules for t in [*m.parameters(), *m.buffers()] if t.is_cuda}

    # Also include small static buffers pre-allocated by PredictorGraph / TalkerGraph __init__.
    for graph_obj in (getattr(model, "predictor_graph", None), getattr(model, "talker_graph", None)):
        if graph_obj is None:
            continue
        for val in vars(graph_obj).values():
            if isinstance(val, torch.Tensor) and val.is_cuda:
                tensors[id(val)] = val
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, torch.Tensor) and item.is_cuda:
                        tensors[id(item)] = item

    for t in tensors.values():
        t.data = t.data.cpu()
    torch.cuda.empty_cache()
    for t in tensors.values():
        t.data = t.data.to(model.device)


def trim_decode_context(model, frames: int = 25) -> None:
    """Decode only the last ``frames`` reference frames as codec context on voice-clone lines.

    ``_prepare_generation`` hands ``ref_codes`` out only for waveform decoding; the talker
    prompt is already built from the full cached reference, so the voice is unchanged.
    25 frames = 2 s of acoustic context."""
    if getattr(model, "_lowvram_runtime_patched", False):
        model._lowvram_stream_context = frames
    if getattr(model, "_lowvram_decode_context", None) is not None:
        model._lowvram_decode_context = frames
        return
    original = model._prepare_generation
    model._lowvram_decode_context = frames

    def patched(*args, **kwargs):
        *rest, ref_codes = original(*args, **kwargs)
        if ref_codes is not None and model._lowvram_decode_context:
            ref_codes = ref_codes[-model._lowvram_decode_context:]
        return (*rest, ref_codes)

    model._prepare_generation = patched


def set_vram_cap(gb: float, device: int = 0) -> None:
    """Hard per-process ceiling. When the caching allocator would grow past it, it frees
    cached blocks and retries instead (a stand-in for ``expandable_segments``, which is not
    available on Windows). Raises OOM only if the real working set doesn't fit."""
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, gb * 2**30 / total), device)


def optimize(
    model,
    *,
    decode_context: int | None = 25,
    vram_cap_gb: float | None = 2.5,
    offload_encoders: bool = True,
    offload_text_projection: bool = False,
    cpu_encode: bool = False,
    fast_kernels: bool = True,
    fast_runtime: bool = True,
    repack: bool = True,
) -> None:
    """Apply the full zero-loss low-VRAM & GPU-efficiency suite.

    Call before the first generation. Pass ``None`` / ``False`` to skip individual stages;
    raise ``vram_cap_gb`` (or set ``None``) for 1.7B models or larger ``max_seq_len``."""
    offload_text_embedding(model, include_projection=offload_text_projection)
    if offload_encoders:
        offload_voice_encoders(model, cpu_encode=cpu_encode)
    if fast_kernels:
        optimize_kernels(model)
    if repack:
        repack_weights(model)
    if decode_context:
        trim_decode_context(model, decode_context)
    if fast_runtime:
        optimize_runtime(model, decode_context=decode_context)
    if vram_cap_gb:
        dev_idx = torch.device(model.device).index
        set_vram_cap(vram_cap_gb, 0 if dev_idx is None else dev_idx)


def from_pretrained(
    model_name: str,
    *,
    device: str = "cuda",
    dtype: Union[str, torch.dtype] = torch.bfloat16,
    max_seq_len: int = 512,
    decode_context: int | None = 25,
    vram_cap_gb: float | None = 2.5,
    offload_text_projection: bool = False,
    cpu_encode: bool = False,
    local_files_only: bool = False,
    **kwargs,
):
    """Load ``FasterQwen3TTS`` via CPU first so ~700+ MiB of offloaded weights never touch VRAM.

    Prevents load-time OOM / Windows shared-VRAM spillover when an 8 GB GPU already has
    5-6 GB occupied by games, desktop apps, or other ML models."""
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)

    from faster_qwen3_tts.model import FasterQwen3TTS
    from faster_qwen3_tts.predictor_graph import PredictorGraph
    from faster_qwen3_tts.talker_graph import TalkerGraph
    from faster_qwen3_tts.utils import suppress_flash_attn_warning

    with suppress_flash_attn_warning():
        from qwen_tts import Qwen3TTSModel

    if vram_cap_gb:
        dev_idx = torch.device(device).index
        set_vram_cap(vram_cap_gb, 0 if dev_idx is None else dev_idx)

    base_model = Qwen3TTSModel.from_pretrained(
        model_name,
        device_map="cpu",
        torch_dtype=dtype,
        attn_implementation="sdpa",
        local_files_only=local_files_only,
        **kwargs,
    )
    inner = base_model.model
    st_model = inner.speech_tokenizer.model

    # 1. Build a lightweight shell on CPU to run all weight-pruning & kernel fusions before GPU upload.
    class _PreUploadShell:
        pass

    shell = _PreUploadShell()
    shell.model = base_model
    shell.device = device
    shell.dtype = dtype
    shell.max_seq_len = max_seq_len

    offload_text_embedding(shell, include_projection=offload_text_projection)
    offload_voice_encoders(shell, cpu_encode=cpu_encode)
    optimize_kernels(shell)

    # 2. Upload only the active decode weights cleanly onto GPU in one contiguous pass (zero holes).
    inner.talker.model.layers.to(device=device, dtype=dtype)
    inner.talker.model.norm.to(device=device, dtype=dtype)
    inner.talker.model.rotary_emb.to(device=device)
    inner.talker.model.codec_embedding.to(device=device, dtype=dtype)
    if not offload_text_projection:
        inner.talker.text_projection.to(device=device, dtype=dtype)
    inner.talker.codec_head.to(device=device, dtype=dtype)
    inner.talker.code_predictor.to(device=device, dtype=dtype)
    st_model.decoder.to(device=device, dtype=dtype)

    base_model.device = torch.device(device)
    inner.speech_tokenizer.device = torch.device(device)

    talker = inner.talker
    talker_config = inner.config.talker_config
    predictor = talker.code_predictor
    pred_config = predictor.model.config

    predictor_graph = PredictorGraph(
        predictor, pred_config, talker_config.hidden_size,
        device=device, dtype=dtype, do_sample=True, top_k=50, temperature=0.9,
    )
    talker_graph = TalkerGraph(
        talker.model, talker_config, device=device, dtype=dtype, max_seq_len=max_seq_len,
    )

    wrapper = FasterQwen3TTS(
        base_model=base_model,
        predictor_graph=predictor_graph,
        talker_graph=talker_graph,
        device=device,
        dtype=dtype,
        max_seq_len=max_seq_len,
    )
    if decode_context:
        trim_decode_context(wrapper, decode_context)
    optimize_runtime(wrapper, decode_context=decode_context)
    return wrapper
