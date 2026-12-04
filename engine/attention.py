import torch


def reference_attention(q, k, v, table, lengths):
    """Independent FP32 gather and dense softmax for one already-rotated query."""
    rows = []
    page = k.size(1)
    groups = q.size(1) // k.size(2)
    for i, length in enumerate(lengths.tolist()):
        positions = torch.arange(length, device=q.device)
        pages = table[i, positions // page].long()
        slots = positions % page
        keys = k[pages, slots].float().repeat_interleave(groups, dim=1)
        vals = v[pages, slots].float().repeat_interleave(groups, dim=1)
        scores = torch.einsum("hd,thd->ht", q[i].float(), keys) * q.size(-1) ** -0.5
        rows.append(torch.einsum("ht,thd->hd", scores.softmax(-1), vals))
    return torch.stack(rows).to(q.dtype)


class FlashDecode:
    def __init__(self, device, graph_batch=None, max_pages=None):
        from flashinfer import BatchDecodeWithPagedKVCacheWrapper
        workspace = torch.empty(128 * 1024**2, dtype=torch.uint8, device=device)
        self.graph_mode = graph_batch is not None
        options = {}
        if self.graph_mode:
            def indices(n):
                return torch.empty(n, dtype=torch.int32, device=device)
            options = dict(use_cuda_graph=True, paged_kv_indptr_buffer=indices(graph_batch+1),
                           paged_kv_indices_buffer=indices(graph_batch*max_pages),
                           paged_kv_last_page_len_buffer=indices(graph_batch))
        self.wrapper = BatchDecodeWithPagedKVCacheWrapper(workspace, "NHD", use_tensor_cores=True, **options)

    def plan(self, pages, lengths, size, hq, hk, dim, dtype):
        # The last page is trimmed to the valid range even for a fixed-capacity slot.
        sizes = [(n + size - 1) // size for n in lengths]
        ends = [0]
        flat = []
        for ids, count in zip(pages, sizes):
            flat.extend(ids[:count])
            ends.append(len(flat))
        last = [(n - 1) % size + 1 for n in lengths]
        integer = lambda data: torch.tensor(data, dtype=torch.int32)
        self.plan_indices(integer(ends), integer(flat), integer(last), hq, hk, dim, size, dtype)

    def plan_indices(self, indptr, indices, last, hq, hk, dim, size, dtype):
        # The FA2 graph scheduler uses its split/merge path to mask padded CTAs.
        # Forcing disable_split_kv on 0.6.6 can launch unmasked padded blocks.
        self.wrapper.plan(indptr, indices, last, hq, hk, dim, size, pos_encoding_mode="NONE",
                          q_data_type=dtype, kv_data_type=dtype)

    def run(self, q, k, v):
        return self.wrapper.run(q, (k, v))

