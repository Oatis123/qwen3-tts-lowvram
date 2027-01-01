"""Runtime, CUDA-graph, prefill, sampling, and streaming-vocoder optimizations for FasterQwen3TTS.

Eliminates:
- Prefill ``DynamicCache`` double allocation, 29 unused ``hidden_states`` tensors, full-sequence
  ``codec_head`` GEMM, and generator-frame VRAM retention leaks during vocoder peaks.
- Duplicate private CUDA graph memory pools (PredictorGraph + TalkerGraph now share one pool).
- 15 per-frame cache-zeroing kernels + 15 eager codebook embedding lookups between graphs.
- Per-frame ``token_history.unique()`` CPU-GPU synchronization & radix sort (replaced by ``seen_mask``).
- 1,023 single-element CUDA fill kernels per utterance for ``suppress_mask``.
- Phase-1 streaming vocoder 57-frame calibration buildup (uses exact ``decode_upsample_rate = 1920``
  and slices new PCM samples on GPU before D2H transfer).
"""
from __future__ import annotations

import time
import types
from typing import Any, Dict, Generator, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F


def fast_sample_logits(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    do_sample: bool,
    suppress_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """In-place friendly sampling that avoids full-vocab sort/scatter while preserving exact RNG order."""
    logits = logits.clone()
    if suppress_mask is not None:
        logits.masked_fill_(suppress_mask, float("-inf"))
    if not do_sample:
        return torch.argmax(logits, dim=-1)
    if temperature != 1.0:
        logits.div_(temperature)
    vocab = logits.size(-1)
    k = min(top_k, vocab) if top_k > 0 else vocab
    if k < vocab:
        topk_vals, _ = torch.topk(logits, k)
        cutoff = topk_vals[..., -1:]
        if top_p < 1.0:
            # topk_vals is already sorted descending; compute nucleus threshold on k elements instead of V.
            probs_k = F.softmax(topk_vals, dim=-1)
            cum_probs = torch.cumsum(probs_k, dim=-1)
            remove_k = cum_probs > top_p
            remove_k[..., 0] = False
            kept_vals = topk_vals.masked_fill(remove_k, float("inf"))
            cutoff = kept_vals.min(dim=-1, keepdim=True).values
        logits.masked_fill_(logits < cutoff, float("-inf"))
    elif top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        remove = torch.cumsum(probs, dim=-1) > top_p
        remove[..., 0] = False
        sorted_logits.masked_fill_(remove, float("-inf"))
        logits.scatter_(-1, sorted_indices, sorted_logits)
    return torch.multinomial(F.softmax(logits, dim=-1), 1).squeeze(-1)


def _reset_cache_lengths_only(static_cache) -> None:
    """Reset ``cumulative_length`` counters without launching 56 MiB of dead ``keys/values.zero_()`` kernels."""
    for layer in static_cache.layers:
        if layer.is_initialized:
            layer.cumulative_length.zero_()


def _patch_predictor_graph(pg, talker_hidden_size: int) -> None:
    """Fuse cache-length reset and 16-codebook embedding accumulation inside ``PredictorGraph``."""
    if getattr(pg, "_lowvram_patched", False):
        return

    pg.summed_embed_buf = torch.zeros(1, 1, talker_hidden_size, dtype=pg.dtype, device=pg.device)

    def _full_loop_fast(self):
        for layer in self.static_cache.layers:
            layer.cumulative_length.zero_()

        # Accumulate the 16 codebook embeddings in FP32 to match torch.cat(...).sum(1) rounding;
        # sequential BF16 add_() drifts by ~0.004 and diverges talker hidden states within 1-2 steps.
        embed_sum = self.input_buf[:, 1:2, :].float()
        h = self.small_to_mtp(self.input_buf)

        # Keep stock self.prefill_attn (68 bytes) so SDPA selects the exact same kernel & BF16 rounding.
        out = self.pred_model(
            inputs_embeds=h,
            attention_mask=self.prefill_attn,
            past_key_values=self.static_cache,
            cache_position=self.prefill_cache_pos,
            use_cache=True,
        )
        h = out.last_hidden_state

        logits = self.lm_heads[0](h[:, -1:, :])
        tok = fast_sample_logits(
            logits[:, 0, :],
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            do_sample=self.do_sample,
        )
        self.output_tokens[0] = tok[0]

        for cb_idx in range(1, self.num_codebooks):
            raw_emb = self.codec_embeds[cb_idx - 1](tok.unsqueeze(0))
            embed_sum.add_(raw_emb.float())
            emb = self.small_to_mtp(raw_emb)

            out = self.pred_model(
                inputs_embeds=emb,
                attention_mask=self.decode_attn[cb_idx - 1],
                past_key_values=self.static_cache,
                cache_position=self.decode_cache_positions[cb_idx - 1],
                use_cache=True,
            )
            h = out.last_hidden_state
            logits = self.lm_heads[cb_idx](h[:, -1:, :])
            tok = fast_sample_logits(
                logits[:, 0, :],
                temperature=self.temperature,
                top_k=self.top_k,
                top_p=self.top_p,
                do_sample=self.do_sample,
            )
            self.output_tokens[cb_idx] = tok[0]

        embed_sum.add_(self.codec_embeds[self.num_codebooks - 1](tok.unsqueeze(0)).float())
        self.summed_embed_buf.copy_(embed_sum.to(self.dtype))
        return self.output_tokens

    @torch.inference_mode()
    def capture_fast(self, num_warmup: int = 3, pool=None):
        self._init_cache_layers()
        self._build_attention_masks()

        for _ in range(num_warmup):
            self._full_loop()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        with torch.cuda.device(self.device_index):
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                self.graph = torch.cuda.CUDAGraph()
                self._full_loop()
                torch.cuda.synchronize()
                with torch.cuda.graph(self.graph, pool=pool):
                    self._full_loop()

        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self.captured = True

    @torch.inference_mode()
    def run_fast(self, pred_input: torch.Tensor) -> torch.Tensor:
        self.input_buf.copy_(pred_input)
        self.graph.replay()
        return self.output_tokens.clone()

    @torch.inference_mode()
    def run_with_sum(self, past_hidden: torch.Tensor, last_id_hidden: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        self.input_buf[:, 0:1, :].copy_(past_hidden)
        self.input_buf[:, 1:2, :].copy_(last_id_hidden)
        self.graph.replay()
        return self.output_tokens, self.summed_embed_buf

    pg._full_loop = types.MethodType(_full_loop_fast, pg)
    pg.capture = types.MethodType(capture_fast, pg)
    pg.run = types.MethodType(run_fast, pg)
    pg.run_with_sum = types.MethodType(run_with_sum, pg)
    pg._lowvram_patched = True


def _patch_talker_graph(tg, codec_head: torch.nn.Module, config) -> None:
    """Eliminate 512/2048-tensor mask table and fuse mask update + codec_head + pos increment into TalkerGraph."""
    if getattr(tg, "_lowvram_patched", False):
        return

    tg.codec_head = codec_head
    tg.min_val = torch.finfo(tg.dtype).min
    tg.attn_mask = torch.full((1, 1, 1, tg.max_seq_len), tg.min_val, dtype=tg.dtype, device=tg.device)
    tg.attn_mask_table = None
    tg.logits_buf = torch.zeros(1, config.vocab_size, dtype=tg.dtype, device=tg.device)

    # Precompute static suppression & repetition-penalty buffers once for the lifetime of the model.
    vocab_size = config.vocab_size
    eos_id = config.codec_eos_token_id
    suppress = torch.zeros(vocab_size, dtype=torch.bool, device=tg.device)
    suppress[max(0, vocab_size - 1024):] = True
    if 0 <= eos_id < vocab_size:
        suppress[eos_id] = False
    suppress_with_eos = suppress.clone()
    if 0 <= eos_id < vocab_size:
        suppress_with_eos[eos_id] = True

    tg.suppress_mask = suppress.unsqueeze(0)
    tg.suppress_mask_with_eos = suppress_with_eos.unsqueeze(0)
    tg.seen_mask = torch.zeros(1, vocab_size, dtype=torch.bool, device=tg.device)

    def _set_state_at(self, prefill_len: int, pad_count: int = 0, rope_delta: float = 0.0):
        for layer in self.static_cache.layers:
            layer.cumulative_length.fill_(prefill_len)
        self.cache_position.fill_(prefill_len)
        self.position_ids.fill_(float(prefill_len) + rope_delta)
        self.attn_mask.fill_(self.min_val)
        if prefill_len > pad_count:
            self.attn_mask[..., pad_count:prefill_len] = 0.0

    def _decode_step_fast(self):
        self.attn_mask.index_fill_(3, self.cache_position, 0.0)
        out = self.model(
            inputs_embeds=self.input_buf,
            attention_mask=self.attn_mask,
            past_key_values=self.static_cache,
            cache_position=self.cache_position,
            position_ids=self.position_ids,
            use_cache=True,
        )
        self.output_buf.copy_(out.last_hidden_state)
        self.logits_buf.copy_(self.codec_head(out.last_hidden_state[:, -1, :]))
        self.cache_position.add_(1)
        self.position_ids.add_(1.0)

    @torch.inference_mode()
    def capture_fast(self, prefill_len: int = 100, num_warmup: int = 3, pool=None):
        self._init_cache_layers()
        w_pos = min(max(1, int(prefill_len)), max(1, self.max_seq_len - (num_warmup + 4)))

        self._set_state_at(w_pos)
        for _ in range(num_warmup):
            self._decode_step()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        with torch.cuda.device(self.device_index):
            self.graph = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                self._set_state_at(w_pos)
                self._decode_step()
                torch.cuda.synchronize()

                self._set_state_at(w_pos)
                with torch.cuda.graph(self.graph, pool=pool):
                    self._decode_step()

        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self.captured = True

    @torch.inference_mode()
    def step_fast(self, input_embeds: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        self.input_buf.copy_(input_embeds)
        self.graph.replay()
        return self.output_buf, self.logits_buf

    @torch.inference_mode()
    def run_compat(self, input_embeds: torch.Tensor, position: int) -> torch.Tensor:
        # Backwards compatibility if an external caller invokes talker_graph.run(embeds, position).
        self._set_state_at(position)
        self.input_buf.copy_(input_embeds)
        self.graph.replay()
        return self.output_buf

    tg._set_state_at = types.MethodType(_set_state_at, tg)
    tg._decode_step = types.MethodType(_decode_step_fast, tg)
    tg.capture = types.MethodType(capture_fast, tg)
    tg.step = types.MethodType(step_fast, tg)
    tg.run = types.MethodType(run_compat, tg)
    tg._lowvram_patched = True


def _prefill_direct(
    talker,
    talker_input_embeds: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    talker_graph,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Prefill directly into ``talker_graph.static_cache`` without ``DynamicCache`` or 29 hidden_states."""
    bsz, seq_len, _ = talker_input_embeds.shape
    if seq_len > talker_graph.max_seq_len:
        raise RuntimeError(
            f"Input is too long: prefill has {seq_len} tokens but max_seq_len={talker_graph.max_seq_len}. "
            "Increase max_seq_len or use shorter text / reference audio."
        )

    talker_graph._init_cache_layers()
    _reset_cache_lengths_only(talker_graph.static_cache)

    pad_count = 0
    rope_delta = 0.0
    position_ids = None
    prefill_mask = None

    if attention_mask is not None and bsz == 1:
        # In FasterQwen3TTS single-utterance mode, batch=1 is never left-padded; verify only if needed.
        # Avoid GPU->CPU sync when we came from _build_talker_inputs_local with batch=1.
        pass
    elif attention_mask is not None:
        pads = int((attention_mask[0] == 0).sum().item())
        if pads > 0:
            pad_count = pads
            prefill_mask = attention_mask
            position_ids, rope_deltas = talker.get_rope_index(attention_mask)
            delta0 = (1 - attention_mask).sum(dim=-1).unsqueeze(1)
            rope_delta = float((rope_deltas - delta0)[0, 0].item())

    out = talker.model(
        input_ids=None,
        attention_mask=prefill_mask,
        position_ids=position_ids,
        past_key_values=talker_graph.static_cache,
        inputs_embeds=talker_input_embeds,
        use_cache=True,
        output_attentions=False,
        output_hidden_states=False,
    )
    past_hidden = out.last_hidden_state[:, -1:, :].clone()
    logits = talker.codec_head(past_hidden[:, 0, :])
    del out

    # Prepare TalkerGraph static buffers for decode step 0 (position == seq_len).
    talker_graph.cache_position.fill_(seq_len)
    talker_graph.position_ids.fill_(float(seq_len) + rope_delta)
    talker_graph.attn_mask.fill_(talker_graph.min_val)
    if seq_len > pad_count:
        talker_graph.attn_mask[..., pad_count:seq_len] = 0.0

    return past_hidden, logits, seq_len


@torch.inference_mode()
def lowvram_generate_streaming(
    talker,
    talker_input_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    trailing_text_hiddens: torch.Tensor,
    tts_pad_embed: torch.Tensor,
    config,
    predictor_graph,
    talker_graph,
    max_new_tokens: int = 2048,
    min_new_tokens: int = 2,
    temperature: float = 0.9,
    top_k: int = 50,
    top_p: float = 1.0,
    do_sample: bool = True,
    repetition_penalty: float = 1.05,
    chunk_size: int = 12,
) -> Generator[Tuple[torch.Tensor, dict], None, None]:
    """Zero-leak, zero-``unique()``-sync streaming token generator."""
    eos_id = config.codec_eos_token_id
    talker_codec_embed = talker.get_input_embeddings()

    t_start = time.perf_counter()
    past_hidden, logits, prefill_len = _prefill_direct(
        talker=talker,
        talker_input_embeds=talker_input_embeds,
        attention_mask=attention_mask,
        talker_graph=talker_graph,
    )

    first_mask = talker_graph.suppress_mask_with_eos if min_new_tokens > 0 else talker_graph.suppress_mask
    token = fast_sample_logits(
        logits,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        do_sample=do_sample,
        suppress_mask=first_mask,
    )
    del logits

    seen_mask = talker_graph.seen_mask
    seen_mask.zero_()

    t_prefill = time.perf_counter() - t_start
    trailing_len = trailing_text_hiddens.shape[1]
    max_decode_steps = min(max_new_tokens, max(0, talker_graph.max_seq_len - 1 - prefill_len))

    chunk_buffer: list[torch.Tensor] = []
    total_steps = 0
    chunk_count = 0
    chunk_start = time.perf_counter()

    for step_idx in range(max_decode_steps):
        if step_idx >= min_new_tokens and token.item() == eos_id:
            break

        tok_2d = token.view(1, 1)
        last_id_hidden = talker_codec_embed(tok_2d)
        codebook_token_ids, summed_embed = predictor_graph.run_with_sum(past_hidden, last_id_hidden)

        chunk_buffer.append(torch.cat([token.view(1), codebook_token_ids.clone()]))
        seen_mask.scatter_(1, tok_2d, True)

        text_add = trailing_text_hiddens[:, step_idx : step_idx + 1, :] if step_idx < trailing_len else tts_pad_embed
        inputs_embeds = summed_embed + text_add

        hidden_states, step_logits = talker_graph.step(inputs_embeds)
        past_hidden.copy_(hidden_states)

        if repetition_penalty != 1.0:
            penalized = torch.where(
                step_logits > 0,
                step_logits / repetition_penalty,
                step_logits * repetition_penalty,
            )
            step_logits = torch.where(seen_mask, penalized, step_logits)

        cur_mask = talker_graph.suppress_mask_with_eos if (step_idx + 1) < min_new_tokens else talker_graph.suppress_mask
        token = fast_sample_logits(
            step_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            do_sample=do_sample,
            suppress_mask=cur_mask,
        )

        if len(chunk_buffer) >= chunk_size:
            chunk_decode_time = time.perf_counter() - chunk_start
            total_steps += len(chunk_buffer)
            yield torch.stack(chunk_buffer), {
                "chunk_index": chunk_count,
                "chunk_steps": len(chunk_buffer),
                "prefill_ms": t_prefill * 1000.0 if chunk_count == 0 else 0.0,
                "decode_ms": chunk_decode_time * 1000.0,
                "total_steps_so_far": total_steps,
                "is_final": False,
            }
            chunk_buffer = []
            chunk_count += 1
            chunk_start = time.perf_counter()

    if chunk_buffer:
        chunk_decode_time = time.perf_counter() - chunk_start
        total_steps += len(chunk_buffer)
        yield torch.stack(chunk_buffer), {
            "chunk_index": chunk_count,
            "chunk_steps": len(chunk_buffer),
            "prefill_ms": t_prefill * 1000.0 if chunk_count == 0 else 0.0,
            "decode_ms": chunk_decode_time * 1000.0,
            "total_steps_so_far": total_steps,
            "is_final": True,
        }


@torch.inference_mode()
def lowvram_generate(
    talker,
    talker_input_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    trailing_text_hiddens: torch.Tensor,
    tts_pad_embed: torch.Tensor,
    config,
    predictor_graph,
    talker_graph,
    max_new_tokens: int = 2048,
    min_new_tokens: int = 2,
    temperature: float = 0.9,
    top_k: int = 50,
    top_p: float = 1.0,
    do_sample: bool = True,
    repetition_penalty: float = 1.05,
) -> Tuple[Optional[torch.Tensor], dict]:
    """Non-streaming counterpart using the same zero-leak prefill & graphed decode loop."""
    t0 = time.perf_counter()
    chunks = []
    prefill_ms = 0.0
    for chunk, info in lowvram_generate_streaming(
        talker=talker,
        talker_input_embeds=talker_input_embeds,
        attention_mask=attention_mask,
        trailing_text_hiddens=trailing_text_hiddens,
        tts_pad_embed=tts_pad_embed,
        config=config,
        predictor_graph=predictor_graph,
        talker_graph=talker_graph,
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        do_sample=do_sample,
        repetition_penalty=repetition_penalty,
        chunk_size=max(1, max_new_tokens),
    ):
        if info["chunk_index"] == 0:
            prefill_ms = info["prefill_ms"]
        chunks.append(chunk)

    torch.cuda.synchronize()
    total_s = time.perf_counter() - t0
    decode_s = max(0.0, total_s - prefill_ms / 1000.0)
    if not chunks:
        return None, {"prefill_ms": prefill_ms, "decode_s": decode_s, "steps": 0, "ms_per_step": 0.0, "steps_per_s": 0.0}
    all_codes = torch.cat(chunks, dim=0)
    n_steps = int(all_codes.shape[0])
    return all_codes, {
        "prefill_ms": prefill_ms,
        "decode_s": decode_s,
        "steps": n_steps,
        "ms_per_step": (decode_s / n_steps * 1000.0) if n_steps > 0 else 0.0,
        "steps_per_s": (n_steps / decode_s) if decode_s > 0 else 0.0,
    }


def _decode_streaming_chunks_12hz(
    speech_tokenizer,
    chunk_iter,
    ref_codes: Optional[torch.Tensor],
    context_frames: Optional[int],
) -> Generator[Tuple[np.ndarray, int, dict], None, None]:
    """Constant-window streaming vocoder decode without Phase-1 57-frame accumulation.

    Uses the exact architectural upsample factor (1920 samples/frame) from chunk 0 onward,
    slices only the newly generated samples on GPU, and transfers 4x less data over PCIe.
    When ``context_frames`` is ``None``, the full ``ref_codes`` is kept until generated frames
    reach 25, matching untrimmed reference behavior without the calibration growth bug.
    """
    st_model = speech_tokenizer.model
    upsample = int(speech_tokenizer.get_decode_upsample_rate())
    sr = int(speech_tokenizer.get_output_sample_rate())
    decoder = st_model.decoder
    device = speech_tokenizer.device

    steady_ctx = 25 if context_frames is None else int(context_frames)
    left_codes: Optional[torch.Tensor] = None
    if ref_codes is not None:
        if context_frames is None:
            left_codes = ref_codes.to(device=device, dtype=torch.long)
        elif steady_ctx > 0:
            left_codes = ref_codes[-steady_ctx:].to(device=device, dtype=torch.long)

    gen_so_far = 0
    for codec_chunk, timing in chunk_iter:
        n_new = int(codec_chunk.shape[0])
        gen_so_far += n_new
        if left_codes is not None and left_codes.shape[0] > 0:
            n_ctx = int(left_codes.shape[0])
            window = torch.cat([left_codes, codec_chunk], dim=0)
        else:
            n_ctx = 0
            window = codec_chunk

        # decoder expects [B=1, Q=16, T]
        wav = decoder(window.transpose(0, 1).unsqueeze(0))
        start_sample = n_ctx * upsample
        end_sample = (n_ctx + n_new) * upsample
        new_audio = wav[0, 0, start_sample:end_sample].to(torch.float32).cpu().numpy()
        del wav

        if steady_ctx > 0:
            if context_frames is None and gen_so_far < steady_ctx:
                left_codes = window
            else:
                left_codes = window[-steady_ctx:]
        else:
            left_codes = None

        yield new_audio, sr, timing


def optimize_runtime(model, *, decode_context: Optional[int] = 25) -> None:
    """Patch CUDA graph capture, shared graph pool, zero-leak prefill, and constant-window streaming."""
    if getattr(model, "_lowvram_runtime_patched", False):
        model._lowvram_stream_context = None if decode_context is None else int(decode_context)
        return

    inner = model.model.model
    talker = inner.talker
    talker_config = inner.config.talker_config

    _patch_predictor_graph(model.predictor_graph, talker_config.hidden_size)
    _patch_talker_graph(model.talker_graph, talker.codec_head, talker_config)
    model._lowvram_stream_context = None if decode_context is None else int(decode_context)

    def warmup_shared_pool(self, prefill_len: int = 100) -> None:
        if self._warmed_up:
            return
        torch.cuda.empty_cache()
        shared_pool = torch.cuda.graph_pool_handle()
        self.predictor_graph.capture(num_warmup=3, pool=shared_pool)
        self.talker_graph.capture(prefill_len=prefill_len, num_warmup=3, pool=shared_pool)
        torch.cuda.empty_cache()
        self._warmed_up = True

    orig_vc_stream = model.generate_voice_clone_streaming
    orig_vc = model.generate_voice_clone
    orig_cv_stream = model.generate_custom_voice_streaming
    orig_vd_stream = model.generate_voice_design_streaming

    @torch.inference_mode()
    def generate_voice_clone_streaming_fast(
        self,
        text: str,
        language: str,
        ref_audio=None,
        ref_text: str = "",
        max_new_tokens: int = 2048,
        min_new_tokens: int = 2,
        temperature: float = 0.9,
        top_k: int = 50,
        top_p: float = 1.0,
        do_sample: bool = True,
        repetition_penalty: float = 1.05,
        chunk_size: int = 12,
        xvec_only: bool = False,
        non_streaming_mode: Optional[bool] = None,
        append_silence: bool = True,
        parity_mode: bool = False,
        instruct: Optional[str] = None,
        ref_spk=None,
        ref_rvq=None,
        ref_spk_emb=None,
        ref_codes=None,
        voice_clone_prompt: Optional[Union[Dict[str, Any], List[Any]]] = None,
    ):
        if parity_mode or self.speech_tokenizer.get_model_type() != "qwen3_tts_tokenizer_12hz":
            yield from orig_vc_stream(
                text=text, language=language, ref_audio=ref_audio, ref_text=ref_text,
                max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens,
                temperature=temperature, top_k=top_k, top_p=top_p, do_sample=do_sample,
                repetition_penalty=repetition_penalty, chunk_size=chunk_size, xvec_only=xvec_only,
                non_streaming_mode=non_streaming_mode, append_silence=append_silence,
                parity_mode=parity_mode, instruct=instruct, ref_spk=ref_spk, ref_rvq=ref_rvq,
                ref_spk_emb=ref_spk_emb, ref_codes=ref_codes, voice_clone_prompt=voice_clone_prompt,
            )
            return

        self._reject_ggml_cached_reference_args(
            ref_spk=ref_spk, ref_rvq=ref_rvq, ref_spk_emb=ref_spk_emb, ref_codes=ref_codes,
        )
        resolved_ns = self._resolve_non_streaming_mode(non_streaming_mode, default=False)
        m, tkr, cfg, tie, tam, tth, tpe, prep_ref_codes = self._prepare_generation(
            text=text, language=language, ref_audio=ref_audio, ref_text=ref_text,
            xvec_only=xvec_only, non_streaming_mode=resolved_ns, append_silence=append_silence,
            voice_clone_prompt=voice_clone_prompt, instruct=instruct,
        )
        chunk_iter = lowvram_generate_streaming(
            talker=tkr, talker_input_embeds=tie, attention_mask=tam,
            trailing_text_hiddens=tth, tts_pad_embed=tpe, config=cfg,
            predictor_graph=self.predictor_graph, talker_graph=self.talker_graph,
            max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens,
            temperature=temperature, top_k=top_k, top_p=top_p,
            do_sample=do_sample, repetition_penalty=repetition_penalty, chunk_size=chunk_size,
        )
        yield from _decode_streaming_chunks_12hz(
            m.speech_tokenizer, chunk_iter, prep_ref_codes, self._lowvram_stream_context,
        )

    @torch.inference_mode()
    def generate_voice_clone_fast(
        self,
        text: str,
        language: str,
        ref_audio=None,
        ref_text: str = "",
        max_new_tokens: int = 2048,
        min_new_tokens: int = 2,
        temperature: float = 0.9,
        top_k: int = 50,
        top_p: float = 1.0,
        do_sample: bool = True,
        repetition_penalty: float = 1.05,
        xvec_only: bool = False,
        non_streaming_mode: Optional[bool] = None,
        append_silence: bool = True,
        instruct: Optional[str] = None,
        ref_spk=None,
        ref_rvq=None,
        ref_spk_emb=None,
        ref_codes=None,
        voice_clone_prompt: Optional[Union[Dict[str, Any], List[Any]]] = None,
    ):
        if self.speech_tokenizer.get_model_type() != "qwen3_tts_tokenizer_12hz":
            return orig_vc(
                text=text, language=language, ref_audio=ref_audio, ref_text=ref_text,
                max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens,
                temperature=temperature, top_k=top_k, top_p=top_p, do_sample=do_sample,
                repetition_penalty=repetition_penalty, xvec_only=xvec_only,
                non_streaming_mode=non_streaming_mode, append_silence=append_silence,
                instruct=instruct, ref_spk=ref_spk, ref_rvq=ref_rvq,
                ref_spk_emb=ref_spk_emb, ref_codes=ref_codes, voice_clone_prompt=voice_clone_prompt,
            )

        self._reject_ggml_cached_reference_args(
            ref_spk=ref_spk, ref_rvq=ref_rvq, ref_spk_emb=ref_spk_emb, ref_codes=ref_codes,
        )
        resolved_ns = self._resolve_non_streaming_mode(non_streaming_mode, default=False)
        m, tkr, cfg, tie, tam, tth, tpe, prep_ref_codes = self._prepare_generation(
            text=text, language=language, ref_audio=ref_audio, ref_text=ref_text,
            xvec_only=xvec_only, non_streaming_mode=resolved_ns, append_silence=append_silence,
            voice_clone_prompt=voice_clone_prompt, instruct=instruct,
        )
        codec_ids, _ = lowvram_generate(
            talker=tkr, talker_input_embeds=tie, attention_mask=tam,
            trailing_text_hiddens=tth, tts_pad_embed=tpe, config=cfg,
            predictor_graph=self.predictor_graph, talker_graph=self.talker_graph,
            max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens,
            temperature=temperature, top_k=top_k, top_p=top_p,
            do_sample=do_sample, repetition_penalty=repetition_penalty,
        )
        if codec_ids is None:
            return [np.zeros(1, dtype=np.float32)], self.sample_rate

        st = m.speech_tokenizer
        upsample = int(st.get_decode_upsample_rate())
        sr = int(st.get_output_sample_rate())
        if prep_ref_codes is not None and prep_ref_codes.shape[0] > 0:
            ref_c = prep_ref_codes.to(device=codec_ids.device, dtype=torch.long)
            ref_len = int(ref_c.shape[0])
            codes_for_decode = torch.cat([ref_c, codec_ids], dim=0)
        else:
            ref_len = 0
            codes_for_decode = codec_ids

        wav = st.model.decoder.chunked_decode(codes_for_decode.transpose(0, 1).unsqueeze(0))
        start_sample = ref_len * upsample
        end_sample = int(codes_for_decode.shape[0]) * upsample
        audio = wav[0, 0, start_sample:end_sample].to(torch.float32).cpu().numpy()
        return [audio], sr

    @torch.inference_mode()
    def generate_custom_voice_streaming_fast(
        self,
        text: str,
        speaker: str,
        language: str,
        instruct: Optional[str] = None,
        non_streaming_mode: Optional[bool] = None,
        max_new_tokens: int = 2048,
        min_new_tokens: int = 2,
        temperature: float = 0.9,
        top_k: int = 50,
        top_p: float = 1.0,
        do_sample: bool = True,
        repetition_penalty: float = 1.05,
        chunk_size: int = 12,
    ):
        if self.speech_tokenizer.get_model_type() != "qwen3_tts_tokenizer_12hz":
            yield from orig_cv_stream(
                text=text, speaker=speaker, language=language, instruct=instruct,
                non_streaming_mode=non_streaming_mode, max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens, temperature=temperature, top_k=top_k,
                top_p=top_p, do_sample=do_sample, repetition_penalty=repetition_penalty,
                chunk_size=chunk_size,
            )
            return

        if self.model.model.tts_model_type != "custom_voice":
            raise ValueError("Loaded model does not support custom voice generation")
        self.model._validate_languages([language])
        self.model._validate_speakers([speaker])
        resolved_ns = self._resolve_non_streaming_mode(non_streaming_mode, default=True)
        if self.model.model.tts_model_size in "0b6":
            instruct = None
        m, tkr, cfg, tie, tam, tth, tpe = self._prepare_generation_custom(
            text=text, language=language, speaker=speaker, instruct=instruct, non_streaming_mode=resolved_ns,
        )
        chunk_iter = lowvram_generate_streaming(
            talker=tkr, talker_input_embeds=tie, attention_mask=tam,
            trailing_text_hiddens=tth, tts_pad_embed=tpe, config=cfg,
            predictor_graph=self.predictor_graph, talker_graph=self.talker_graph,
            max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens,
            temperature=temperature, top_k=top_k, top_p=top_p,
            do_sample=do_sample, repetition_penalty=repetition_penalty, chunk_size=chunk_size,
        )
        yield from _decode_streaming_chunks_12hz(
            m.speech_tokenizer, chunk_iter, None, self._lowvram_stream_context,
        )

    @torch.inference_mode()
    def generate_voice_design_streaming_fast(
        self,
        text: str,
        instruct: str,
        language: str,
        non_streaming_mode: Optional[bool] = None,
        max_new_tokens: int = 2048,
        min_new_tokens: int = 2,
        temperature: float = 0.9,
        top_k: int = 50,
        top_p: float = 1.0,
        do_sample: bool = True,
        repetition_penalty: float = 1.05,
        chunk_size: int = 12,
    ):
        if self.speech_tokenizer.get_model_type() != "qwen3_tts_tokenizer_12hz":
            yield from orig_vd_stream(
                text=text, instruct=instruct, language=language,
                non_streaming_mode=non_streaming_mode, max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens, temperature=temperature, top_k=top_k,
                top_p=top_p, do_sample=do_sample, repetition_penalty=repetition_penalty,
                chunk_size=chunk_size,
            )
            return

        if self.model.model.tts_model_type != "voice_design":
            raise ValueError("Loaded model does not support voice design generation")
        self.model._validate_languages([language])
        resolved_ns = self._resolve_non_streaming_mode(non_streaming_mode, default=True)
        m, tkr, cfg, tie, tam, tth, tpe = self._prepare_generation_custom(
            text=text, language=language, speaker=None, instruct=instruct, non_streaming_mode=resolved_ns,
        )
        chunk_iter = lowvram_generate_streaming(
            talker=tkr, talker_input_embeds=tie, attention_mask=tam,
            trailing_text_hiddens=tth, tts_pad_embed=tpe, config=cfg,
            predictor_graph=self.predictor_graph, talker_graph=self.talker_graph,
            max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens,
            temperature=temperature, top_k=top_k, top_p=top_p,
            do_sample=do_sample, repetition_penalty=repetition_penalty, chunk_size=chunk_size,
        )
        yield from _decode_streaming_chunks_12hz(
            m.speech_tokenizer, chunk_iter, None, self._lowvram_stream_context,
        )

    model.warmup = types.MethodType(warmup_shared_pool, model)
    model.generate_voice_clone_streaming = types.MethodType(generate_voice_clone_streaming_fast, model)
    model.generate_voice_clone = types.MethodType(generate_voice_clone_fast, model)
    model.generate_custom_voice_streaming = types.MethodType(generate_custom_voice_streaming_fast, model)
    model.generate_voice_design_streaming = types.MethodType(generate_voice_design_streaming_fast, model)
    model._lowvram_runtime_patched = True
