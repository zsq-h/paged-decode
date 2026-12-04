from functools import partial

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from .attention import FlashDecode, reference_attention

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def load(model_path=None, device="cuda", dtype=None):
    dtype = dtype or (torch.bfloat16 if device.startswith("cuda") else torch.float32)
    source = model_path or MODEL_ID
    opts = {} if model_path else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, **opts)
    model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=dtype,
                                                 attn_implementation="sdpa", **opts)
    return model.eval().to(device), tokenizer


class Decoder:
    def __init__(self, model, capacity, page_size=16, backend="reference",
                 use_cuda_graph=False, max_graph_batch=32, max_pages_per_req=256):
        self.model = model.eval()
        config = model.config
        if config.model_type != "qwen2" or getattr(config, "use_sliding_window", False):
            raise ValueError("expected full-attention Qwen2")
        self.device, self.dtype = model.device, model.dtype
        self.hq, self.hk = config.num_attention_heads, config.num_key_value_heads
        self.dim = config.hidden_size // self.hq
        self.page_size = page_size
        self.capacity = capacity
        self.use_cuda_graph = use_cuda_graph
        self.max_pages_per_req = max_pages_per_req
        if use_cuda_graph and (self.device.type != "cuda" or backend == "reference"
                               or min(max_graph_batch, max_pages_per_req) < 1):
            raise ValueError("CUDA Graph requires a GPU backend and positive bucket dimensions")
        self.bucket_sizes = sorted({2**i for i in range(max_graph_batch.bit_length())} | {max_graph_batch})
        self.graphs = {}
        self.scratch_page = capacity if use_cuda_graph else -1
        shape = (config.num_hidden_layers, capacity + int(use_cuda_graph), page_size, self.hk, self.dim)
        self.k = torch.empty(shape, device=self.device, dtype=self.dtype)
        self.v = torch.empty_like(self.k)
        self.backend = backend
        self.flash = None
        if backend in ("triton", "triton-wide"):
            from kernels.paged_decode import paged_attention
            self.attend = paged_attention if backend == "triton" else partial(paged_attention, pages_per_tile=4)
        elif backend == "flashinfer":
            self.flash = None if use_cuda_graph else FlashDecode(self.device)
            self.attend = None
        elif backend == "triton-flash":
            from kernels.paged_decode import paged_attention_flash
            self.attend = paged_attention_flash
        elif backend == "reference":
            self.attend = reference_attention
        else:
            raise ValueError(f"unknown backend {backend}")

    @property
    def bytes_per_token(self):
        return 2 * self.k.size(0) * self.hk * self.dim * self.k.element_size()

    @torch.inference_mode()
    def warm_graphs(self):
        if self.use_cuda_graph:
            from .graph import DecodeBucket
            for size in self.bucket_sizes:
                if size not in self.graphs:
                    self.graphs[size] = DecodeBucket(self, size)

    @torch.inference_mode()
    def prompt_state(self, prompt):
        tokens = torch.tensor([prompt], dtype=torch.long, device=self.device)
        out = self.model(tokens, use_cache=True, logits_to_keep=1)
        return out.logits[0, -1], out.past_key_values

    @torch.inference_mode()
    def install_prompt(self, req, pool, state):
        logits, cache = state
        positions = pool.reserve_slots(req, len(req.prompt))
        pages, slots = torch.tensor(positions, device=self.device).unbind(1)
        for layer in range(self.k.size(0)):
            k, v = cache[layer]
            self.k[layer, pages, slots] = k[0].transpose(0, 1)
            self.v[layer, pages, slots] = v[0].transpose(0, 1)
        req.cached = len(req.prompt)
        return logits

    def prefill_logits(self, req, pool):
        return self.install_prompt(req, pool, self.prompt_state(req.prompt))

    def prefill(self, req, pool):
        return int(self.prefill_logits(req, pool).argmax().item())

    @torch.inference_mode()
    def decode_logits(self, batch, pool, inputs):
        return self._step(batch, pool, inputs, tokens_only=False)

    def _step(self, batch, pool, inputs, tokens_only):
        if not batch or len(batch) != len(inputs):
            raise ValueError("one input token required per request")
        past = [r.cached for r in batch]
        lengths = [n + 1 for n in past]
        if self.use_cuda_graph and (len(batch) > self.bucket_sizes[-1]
                or max(lengths) > self.max_pages_per_req * self.page_size or pool.capacity > self.capacity):
            raise ValueError("batch or sequence exceeds CUDA Graph limits")
        slots = [pool.reserve_slots(r, 1)[0] for r in batch]
        pages = [r.pages[:(n + self.page_size - 1) // self.page_size] for r, n in zip(batch, lengths)]
        if self.use_cuda_graph:
            from .graph import DecodeBucket
            size = next(b for b in self.bucket_sizes if b >= len(batch))
            if size not in self.graphs:
                self.graphs[size] = DecodeBucket(self, size)
            result = self.graphs[size].run(self, inputs, slots, pages, lengths, tokens_only)
        else:
            physical, offsets = torch.tensor(slots, device=self.device).unbind(1)
            positions = torch.tensor(past, device=self.device)[:, None]
            table = lens = None
            if self.flash:
                self.flash.plan(pages, lengths, self.page_size, self.hq, self.hk, self.dim, self.dtype)
            else:
                width = max(map(len, pages))
                table = torch.tensor([ids + [0] * (width - len(ids)) for ids in pages],
                                     dtype=torch.int32, device=self.device)
                lens = torch.tensor(lengths, dtype=torch.int32, device=self.device)
            ids = torch.tensor(inputs, device=self.device)
            workspace = None
            if self.backend == "triton-flash":
                from kernels.paged_decode import model_split_config
                bucket = next((b for b in self.bucket_sizes if b >= len(batch)),len(batch))
                workspace = model_split_config(self.dim,bucket)
            logits = self._forward(ids, positions, physical, offsets, table, lens, self.flash, workspace)
            result = logits.argmax(-1).tolist() if tokens_only else logits
        for req in batch:
            req.cached += 1
        return result

    def _forward(self, ids, positions, physical, offsets, table, lens, flash, workspace=None):
        base = self.model.model
        x = base.embed_tokens(ids)
        cos, sin = base.rotary_emb(x, positions)
        for i, layer in enumerate(base.layers):
            norm = layer.input_layernorm(x)
            attn = layer.self_attn
            q = attn.q_proj(norm).reshape(-1, self.hq, 1, self.dim)
            k = attn.k_proj(norm).reshape(-1, self.hk, 1, self.dim)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            v = attn.v_proj(norm).reshape(-1, self.hk, self.dim)
            if self.device.type == "cuda":
                from kernels.paged_decode import write_kv_paged
                write_kv_paged(k.squeeze(2), v, self.k[i], self.v[i], physical, offsets, scratch=self.scratch_page)
            else:
                self.k[i, physical, offsets] = k.squeeze(2)
                self.v[i, physical, offsets] = v
            q = q.squeeze(2).contiguous()
            if flash:
                y = flash.run(q, self.k[i], self.v[i])
            else:
                y = self.attend(q, self.k[i], self.v[i], table, lens, **(workspace or {}))
            x = x + attn.o_proj(y.reshape(ids.size(0), -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.model.lm_head(base.norm(x))

    @torch.inference_mode()
    def decode(self, batch, pool):
        return self._step(batch, pool, [r.output[-1] for r in batch], tokens_only=True)

