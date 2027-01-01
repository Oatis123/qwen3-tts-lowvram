"""Unit and numerical-parity tests for qwen3_tts_lowvram (CPU-safe, zero GPU contention)."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

HF_CACHE = Path(r"S:\GitHubProjects\Static-Chan\Vivion-Voice\Qwen3-TTS\hf_cache")
REF_WAV = Path(r"S:\GitHubProjects\Static-Chan\Vivion-Voice\Qwen3-TTS\vivion_s1002.wav")
if HF_CACHE.exists() and "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = str(HF_CACHE)

import torch
import torch.nn.functional as F
from transformers import StaticCache

from qwen3_tts_lowvram import (
    CpuEmbedding,
    CpuModule,
    offload_text_embedding,
    offload_voice_encoders,
    optimize_kernels,
)
from qwen3_tts_lowvram._kernels import (
    ATTENTION_KEY,
    Precomputed1DRotaryEmbedding,
    _lowvram_sdpa_attention_forward,
    patch_codec_decoder,
    patch_rms_norms,
    register_lowvram_attention,
)
from qwen3_tts_lowvram._runtime import fast_sample_logits


def test_cpu_embedding_and_module_chaining():
    emb = torch.nn.Embedding(100, 32, dtype=torch.bfloat16)
    proj = torch.nn.Sequential(
        torch.nn.Linear(32, 32, dtype=torch.bfloat16),
        torch.nn.SiLU(),
        torch.nn.Linear(32, 16, dtype=torch.bfloat16),
    )
    ids = torch.tensor([[1, 5, 42, 99]], dtype=torch.long)
    ref = proj(emb(ids))

    cpu_emb = CpuEmbedding(emb, "cpu")
    cpu_proj = CpuModule(proj, "cpu")
    got = cpu_proj(cpu_emb(ids))
    assert torch.equal(ref, got)


def test_fast_sample_logits_exact_rng_and_greedy_parity():
    from faster_qwen3_tts.sampling import apply_repetition_penalty, sample_logits

    torch.manual_seed(77)
    logits = torch.randn(1, 3072, dtype=torch.bfloat16) * 3.0
    suppress = torch.zeros(3072, dtype=torch.bool)
    suppress[2048:] = True
    suppress[2150] = False

    # Greedy parity
    t_ref = sample_logits(logits, temperature=0.9, top_k=50, top_p=1.0, do_sample=False, suppress_mask=suppress)
    t_fast = fast_sample_logits(
        logits, temperature=0.9, top_k=50, top_p=1.0, do_sample=False, suppress_mask=suppress.unsqueeze(0),
    )
    assert torch.equal(t_ref, t_fast)

    # Fixed-seed sampling parity (top_k=50, top_p=1.0)
    torch.manual_seed(1234)
    s_ref = sample_logits(logits, temperature=0.9, top_k=50, top_p=1.0, do_sample=True, suppress_mask=suppress)
    torch.manual_seed(1234)
    s_fast = fast_sample_logits(
        logits, temperature=0.9, top_k=50, top_p=1.0, do_sample=True, suppress_mask=suppress.unsqueeze(0),
    )
    assert torch.equal(s_ref, s_fast)

    # Nucleus top_p < 1.0 + top_k=50 fixed-seed parity
    torch.manual_seed(4321)
    p_ref = sample_logits(logits, temperature=0.8, top_k=50, top_p=0.85, do_sample=True, suppress_mask=suppress)
    torch.manual_seed(4321)
    p_fast = fast_sample_logits(
        logits, temperature=0.8, top_k=50, top_p=0.85, do_sample=True, suppress_mask=suppress.unsqueeze(0),
    )
    assert torch.equal(p_ref, p_fast)

    # Repetition penalty: seen_mask vs token_history.unique()
    history = torch.tensor([10, 42, 10, 512, 2047, 42], dtype=torch.long)
    seen_mask = torch.zeros(1, 3072, dtype=torch.bool)
    seen_mask[0, history] = True
    rep = 1.05

    l1 = apply_repetition_penalty(logits.clone(), history, rep)
    penalized = torch.where(logits > 0, logits / rep, logits * rep)
    l2 = torch.where(seen_mask, penalized, logits)
    assert torch.equal(l1, l2)


def test_gqa_sdpa_zero_copy_matches_repeat_kv():
    from qwen_tts.core.models.modeling_qwen3_tts import repeat_kv

    class DummyAttn(torch.nn.Module):
        num_key_value_groups = 2
        is_causal = True

    mod = DummyAttn()
    mod.eval()
    q = torch.randn(1, 16, 1, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 512, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 8, 512, 128, dtype=torch.bfloat16)
    mask = torch.full((1, 1, 1, 512), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16)
    mask[..., :137] = 0.0

    ref = F.scaled_dot_product_attention(
        q, repeat_kv(k, 2), repeat_kv(v, 2), attn_mask=mask, scale=128**-0.5,
    ).transpose(1, 2).contiguous()
    got, _ = _lowvram_sdpa_attention_forward(mod, q, k, v, mask, scaling=128**-0.5)
    assert torch.equal(ref.reshape(1, 1, -1), got.reshape(1, 1, -1))


def test_full_model_kernels_and_offloads_on_cpu():
    if not HF_CACHE.exists():
        print("SKIP test_full_model_kernels_and_offloads_on_cpu: HF cache not found")
        return
    os.environ["HF_HOME"] = str(HF_CACHE)
    from faster_qwen3_tts.utils import suppress_flash_attn_warning
    with suppress_flash_attn_warning():
        from qwen_tts import Qwen3TTSModel

    base = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        device_map="cpu",
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    )

    class DummyWrapper:
        def __init__(self, m):
            self.model = m
            self.device = "cpu"
            self.dtype = torch.bfloat16
            self.max_seq_len = 512

    wrapper = DummyWrapper(base)
    inner = base.model
    st_model = inner.speech_tokenizer.model

    # Reference outputs BEFORE patching
    torch.manual_seed(99)
    x_prefill = torch.randn(1, 32, 1024, dtype=torch.bfloat16)
    codes = torch.randint(0, 1024, (1, 16, 12), dtype=torch.long)
    with torch.inference_mode():
        ref_talker_out = inner.talker.model(
            inputs_embeds=x_prefill, attention_mask=None, use_cache=False, output_hidden_states=False,
        ).last_hidden_state.clone()
        ref_wav = st_model.decoder(codes).clone()

    # Apply our offloads and kernel patches
    offload_text_embedding(wrapper, include_projection=False)
    offload_voice_encoders(wrapper, cpu_encode=True)
    optimize_kernels(wrapper)

    assert isinstance(inner.talker.model.text_embedding, CpuEmbedding)
    assert not isinstance(inner.talker.text_projection, CpuModule)
    assert isinstance(inner.speaker_encoder, CpuModule)
    assert isinstance(inner.talker.model.rotary_emb, Precomputed1DRotaryEmbedding)
    assert inner.talker.model.config._attn_implementation == ATTENTION_KEY

    # Verify Talker forward parity (F.rms_norm may improve 1-ULP rounding vs unfused double-cast)
    sc = StaticCache(config=inner.config.talker_config, max_cache_len=128)
    dummy_k = torch.zeros(1, 8, 1, 128, dtype=torch.bfloat16)
    for layer in sc.layers:
        layer.lazy_initialization(dummy_k, dummy_k)

    with torch.inference_mode():
        got_talker_out = inner.talker.model(
            inputs_embeds=x_prefill, attention_mask=None, past_key_values=sc, use_cache=True,
        ).last_hidden_state
        got_wav = st_model.decoder(codes)

    # Verify BIT-EXACT (0.0 diff!) parity for both Talker StaticCache prefill and Vocoder decoder
    assert torch.equal(ref_talker_out, got_talker_out), (
        f"Talker max diff: {(ref_talker_out - got_talker_out).abs().max().item()}"
    )
    assert torch.equal(ref_wav, got_wav), (
        f"Vocoder max diff: {(ref_wav - got_wav).abs().max().item()}"
    )

    # Test CPU voice-clone prompt extraction (both ICL and xvec_only)
    if REF_WAV.exists():
        vcp_xvec = base.create_voice_clone_prompt(str(REF_WAV), x_vector_only_mode=True)
        assert vcp_xvec[0].ref_code is None
        assert vcp_xvec[0].ref_spk_embedding.shape == (1024,)

        vcp_icl = base.create_voice_clone_prompt(str(REF_WAV), ref_text="Hello.", x_vector_only_mode=False)
        assert vcp_icl[0].ref_code is not None
        assert vcp_icl[0].ref_code.shape[1] == 16
        # Ensure encoder was detached to CPU and hidden Mimi _embed caches were cleaned up
        assert st_model.encoder is None
        for sub in inner.speech_tokenizer._cpu_encoder.modules():
            assert getattr(sub, "_embed", None) is None


if __name__ == "__main__":
    for fn in (
        test_cpu_embedding_and_module_chaining,
        test_fast_sample_logits_exact_rng_and_greedy_parity,
        test_gqa_sdpa_zero_copy_matches_repeat_kv,
        test_full_model_kernels_and_offloads_on_cpu,
    ):
        t0 = time.perf_counter()
        fn()
        print(f"PASS {fn.__name__} ({time.perf_counter() - t0:.2f}s)")

