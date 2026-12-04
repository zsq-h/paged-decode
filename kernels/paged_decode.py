import triton
import triton.language as tl


@triton.jit
def _decode(Q, K, V, TABLE, LENGTHS, OUT, TABLE_STRIDE,
            HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
            BLOCK: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    kv_head = head // (HQ // HK)
    d = tl.arange(0, D)
    offset = tl.arange(0, BLOCK)
    q = tl.load(Q + (row * HQ + head) * D + d).to(tl.float32)
    length = tl.load(LENGTHS + row)
    m = -float("inf")
    denom = 0.0
    acc = tl.full((D,), 0, tl.float32)
    for tile in range(tl.cdiv(length, BLOCK)):
        pos = tile * BLOCK + offset
        valid = pos < length
        if BLOCK == PAGE:
            phys = tl.load(TABLE + row * TABLE_STRIDE + tile).to(tl.int64)
            slot = phys * PAGE + offset
        else:
            phys = tl.load(TABLE + row * TABLE_STRIDE + pos // PAGE,
                           mask=valid, other=0).to(tl.int64)
            slot = phys * PAGE + offset % PAGE
        addr = ((slot[:, None] * HK + kv_head) * D + d[None, :])
        k = tl.load(K + addr, mask=valid[:, None], other=0).to(tl.float32)
        v = tl.load(V + addr, mask=valid[:, None], other=0).to(tl.float32)
        scores = tl.sum(k * q[None, :], 1) * (D ** -0.5)
        scores = tl.where(valid, scores, -float("inf"))
        new_m = tl.maximum(m, tl.max(scores, 0))
        scale = tl.exp(m - new_m)
        p = tl.exp(scores - new_m)
        denom = denom * scale + tl.sum(p, 0)
        acc = acc * scale + tl.sum(p[:, None] * v, 0)
        m = new_m
    tl.store(OUT + (row * HQ + head) * D + d, acc / denom)


@triton.jit
def _write_kv_paged(K_SRC, V_SRC, K_CACHE, V_CACHE, PHYSICAL, OFFSETS,
                    K_SRC_STRIDE_B, K_SRC_STRIDE_H,
                    V_SRC_STRIDE_B, V_SRC_STRIDE_H,
                    P_STRIDE, O_STRIDE, SCRATCH: tl.constexpr,
                    HK: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr):
    """Fused single-kernel coalesced paged KV cache write (replaces 2 PyTorch scatter launches/layer)."""
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    d = tl.arange(0, D)
    phys = tl.load(PHYSICAL + row * P_STRIDE).to(tl.int64)
    if SCRATCH >= 0:
        prev = tl.load(PHYSICAL + (row - 1) * P_STRIDE, mask=row > 0, other=-1)
        if (phys == SCRATCH) & (prev == SCRATCH):
            return
    off = tl.load(OFFSETS + row * O_STRIDE).to(tl.int64)
    k_val = tl.load(K_SRC + row * K_SRC_STRIDE_B + kv_head * K_SRC_STRIDE_H + d)
    v_val = tl.load(V_SRC + row * V_SRC_STRIDE_B + kv_head * V_SRC_STRIDE_H + d)
    dst_offset = ((phys * PAGE + off) * HK + kv_head) * D + d
    tl.store(K_CACHE + dst_offset, k_val)
    tl.store(V_CACHE + dst_offset, v_val)


@triton.jit
def _decode_gqa_splitk_stage1(
    Q, K, V, TABLE, LENGTHS, MID_O, MID_LSE, OUT,
    TABLE_STRIDE, MAX_SPLITS,
    SM_SCALE_LOG2: tl.constexpr,
    HQ: tl.constexpr, HK: tl.constexpr, G: tl.constexpr, G_PAD: tl.constexpr,
    D: tl.constexpr, PAGE: tl.constexpr, PAGES_PER_TILE: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """GQA-Grouped Tensor-Core Split-K Paged Decode Attention (Stage 1).

    Each CTA processes all G query heads sharing one KV head (eliminating Gx redundant KV HBM reads)
    over a page-aligned split of the sequence, using SM80 Tensor Core tl.dot + base-2 online softmax.
    When NUM_SPLITS == 1, writes directly to OUT and skips Stage 2 reduction.
    """
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)

    g_idx = tl.arange(0, G_PAD)
    g_mask = g_idx < G
    q_heads = kv_head * G + g_idx
    d = tl.arange(0, D)

    length = tl.load(LENGTHS + row)
    total_pages = tl.cdiv(length, PAGE)
    pages_per_split = tl.cdiv(total_pages, NUM_SPLITS)
    start_page = split_id * pages_per_split
    end_page = tl.minimum(start_page + pages_per_split, total_pages)

    if start_page >= end_page:
        if NUM_SPLITS > 1:
            lse_ptrs = MID_LSE + (row * HQ + q_heads) * MAX_SPLITS + split_id
            tl.store(lse_ptrs, -float("inf"), mask=g_mask)
        return

    q_ptrs = Q + (row * HQ + q_heads[:, None]) * D + d[None, :]
    q = tl.load(q_ptrs, mask=g_mask[:, None], other=0.0)

    BLOCK_N: tl.constexpr = PAGE * PAGES_PER_TILE
    offs_n = tl.arange(0, BLOCK_N)

    m = tl.full((G_PAD,), -float("inf"), tl.float32)
    denom = tl.zeros((G_PAD,), tl.float32)
    acc = tl.zeros((G_PAD, D), tl.float32)

    num_tiles = tl.cdiv(end_page - start_page, PAGES_PER_TILE)
    for tile in range(num_tiles):
        p_start = start_page + tile * PAGES_PER_TILE
        pos = p_start * PAGE + offs_n
        valid = pos < length
        if PAGES_PER_TILE == 1:
            phys = tl.load(TABLE + row * TABLE_STRIDE + p_start).to(tl.int64)
            slot = phys * PAGE + offs_n
        else:
            p_ids = p_start + (offs_n // PAGE)
            valid_p = p_ids < end_page
            valid = valid & valid_p
            phys = tl.load(TABLE + row * TABLE_STRIDE + p_ids, mask=valid, other=0).to(tl.int64)
            slot = phys * PAGE + (offs_n % PAGE)

        kv_addr = (slot[:, None] * HK + kv_head) * D + d[None, :]
        k = tl.load(K + kv_addr, mask=valid[:, None], other=0.0)
        v = tl.load(V + kv_addr, mask=valid[:, None], other=0.0)

        scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32, allow_tf32=False) * SM_SCALE_LOG2
        scores = tl.where(valid[None, :], scores, -float("inf"))

        new_m = tl.maximum(m, tl.max(scores, axis=1))
        scale = tl.where(new_m > -float("inf"), tl.math.exp2(m - new_m), 0.0)
        p = tl.where(valid[None, :], tl.math.exp2(scores - new_m[:, None]), 0.0)
        denom = denom * scale + tl.sum(p, axis=1)
        acc = acc * scale[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32, allow_tf32=False)
        m = new_m

    out_val = acc / denom[:, None]
    if NUM_SPLITS == 1:
        out_ptrs = OUT + (row * HQ + q_heads[:, None]) * D + d[None, :]
        tl.store(out_ptrs, out_val.to(OUT.dtype.element_ty), mask=g_mask[:, None])
    else:
        lse = m + tl.math.log2(denom)
        mid_o_ptrs = MID_O + ((row * HQ + q_heads[:, None]) * MAX_SPLITS + split_id) * D + d[None, :]
        mid_lse_ptrs = MID_LSE + (row * HQ + q_heads) * MAX_SPLITS + split_id
        tl.store(mid_o_ptrs, out_val, mask=g_mask[:, None])
        tl.store(mid_lse_ptrs, lse, mask=g_mask)


@triton.jit
def _decode_splitk_reduce(
    MID_O, MID_LSE, OUT,
    MAX_SPLITS,
    HQ: tl.constexpr, D: tl.constexpr, NUM_SPLITS: tl.constexpr, SPLIT_PAD: tl.constexpr,
):
    """Numerically stable log-sum-exp reduction across Split-K partitions (Stage 2)."""
    row = tl.program_id(0)
    head = tl.program_id(1)
    s = tl.arange(0, SPLIT_PAD)
    s_mask = s < NUM_SPLITS
    d = tl.arange(0, D)

    base_lse = (row * HQ + head) * MAX_SPLITS
    lse = tl.load(MID_LSE + base_lse + s, mask=s_mask, other=-float("inf"))
    max_lse = tl.max(lse, axis=0)
    w = tl.where(lse > -float("inf"), tl.math.exp2(lse - max_lse), 0.0)
    w_sum = tl.sum(w, axis=0)
    w = w / w_sum

    o_ptrs = MID_O + (base_lse + s[:, None]) * D + d[None, :]
    valid_split = s_mask & (lse > -float("inf"))
    mid_o = tl.load(o_ptrs, mask=valid_split[:, None], other=0.0)
    out = tl.sum(w[:, None] * mid_o, axis=0)
    tl.store(OUT + (row * HQ + head) * D + d, out.to(OUT.dtype.element_ty))


def write_kv_paged(k_src, v_src, k_cache, v_cache, physical, offsets, *, scratch=-1):
    """Write [B, HK, D] K/V tensors into paged [num_pages, PAGE, HK, D] cache via 1 fused Triton kernel."""
    b, hk, dim = k_src.shape
    page = k_cache.size(1)
    _write_kv_paged[(b, hk)](
        k_src, v_src, k_cache, v_cache, physical, offsets,
        k_src.stride(0), k_src.stride(1),
        v_src.stride(0), v_src.stride(1),
        physical.stride(0), offsets.stride(0), SCRATCH=scratch,
        HK=hk, D=dim, PAGE=page,
        num_warps=2 if dim <= 64 else 4,
    )


def paged_attention(q, k, v, table, lengths, *, pages_per_tile=1):
    import torch
    b, heads, dim = q.shape
    _, page, kv_heads, _ = k.shape
    if pages_per_tile not in (1, 4):
        raise ValueError("supported attention tile widths are one or four pages")
    if heads % kv_heads or not all(triton.next_power_of_2(n) == n for n in (dim, page)):
        raise ValueError("kernel requires GQA grouping and power-of-two head/page dimensions")
    if not all(x.is_contiguous() for x in (q, k, v, table, lengths)):
        raise ValueError("kernel requires contiguous input tensors")
    out = torch.empty_like(q)
    _decode[(b, heads)](q, k, v, table, lengths, out, table.stride(0),
                         heads, kv_heads, dim, page, page * pages_per_tile, num_warps=4)
    return out


def choose_num_splits(batch, kv_heads, max_pages, sm_count=108):
    """Choose Split-K partitions to saturate GPU SMs while avoiding tiny splits."""
    base_ctas = batch * kv_heads
    if max_pages <= 8:
        return 1
    target_ctas = sm_count * 2
    splits = max(1, (target_ctas + base_ctas - 1) // base_ctas)
    # Cap splits so each partition handles >= 4 pages on average and fits clean reduction pad
    max_useful = max(1, max_pages // 4)
    splits = min(splits, max_useful, 16)
    # Snap to {1, 2, 4, 8, 16} for tight Triton specialization cache
    for cand in (16, 8, 4, 2, 1):
        if splits >= cand:
            return cand
    return 1


def model_split_config(dim, bucket):
    # Fixed for the bucket so eager and captured reductions have identical grouping.
    return dict(pages_per_tile=4 if dim >= 128 and bucket >= 4 else 1,
                num_splits=4 if bucket == 16 else 8, num_warps=4)


def paged_attention_flash(
    q, k, v, table, lengths, *,
    num_splits=None, pages_per_tile=None,
    mid_o=None, mid_lse=None, out=None,
    num_warps=None, num_stages=2,
):
    """Triton v3: GQA-Grouped Tensor-Core + Split-K FlashDecoding paged attention."""
    import torch
    b, heads, dim = q.shape
    _, page, kv_heads, _ = k.shape
    if heads % kv_heads or not all(triton.next_power_of_2(n) == n for n in (dim, page)):
        raise ValueError("kernel requires GQA grouping and power-of-two head/page dimensions")
    if not all(x.is_contiguous() for x in (q, k, v, table, lengths)):
        raise ValueError("kernel requires contiguous input tensors")
    if pages_per_tile is None:
        pages_per_tile = 4 if dim >= 128 and b >= 4 else 1
    if num_warps is None:
        num_warps = 4
    if pages_per_tile not in (1, 2, 4):
        raise ValueError("supported pages_per_tile values are 1, 2, or 4")

    g = heads // kv_heads
    g_pad = 16 if g <= 16 else triton.next_power_of_2(g)
    if num_splits is None:
        num_splits = min(8, choose_num_splits(b, kv_heads, table.size(1)))
        if dim >= 128 and b >= 4 and table.size(1) >= 32:
            num_splits = model_split_config(dim,b)["num_splits"]
    if num_splits < 1:
        raise ValueError("num_splits must be positive")
    if out is None:
        out = torch.empty_like(q)
    if out.shape != q.shape or out.device != q.device or out.dtype != q.dtype or not out.is_contiguous():
        raise ValueError("out must match the contiguous query")

    sm_scale_log2 = (dim ** -0.5) * 1.4426950408889634

    if num_splits == 1:
        _decode_gqa_splitk_stage1[(b, kv_heads, 1)](
            q, k, v, table, lengths, out, out, out,
            table.stride(0), 1,
            SM_SCALE_LOG2=sm_scale_log2,
            HQ=heads, HK=kv_heads, G=g, G_PAD=g_pad,
            D=dim, PAGE=page, PAGES_PER_TILE=pages_per_tile,
            NUM_SPLITS=1,
            num_warps=num_warps, num_stages=num_stages,
        )
        return out

    if mid_o is None:
        mid_o = torch.empty((b, heads, num_splits, dim), device=q.device, dtype=torch.float32)
    if mid_lse is None:
        mid_lse = torch.empty((b, heads, num_splits), device=q.device, dtype=torch.float32)

    max_splits = mid_lse.size(2)
    if (mid_lse.shape[:2] != (b, heads) or max_splits < num_splits
            or mid_o.shape != (b, heads, max_splits, dim)
            or any(x.device != q.device or x.dtype != torch.float32 or not x.is_contiguous()
                   for x in (mid_lse, mid_o))):
        raise ValueError("invalid static Split-K workspace")
    split_pad = max(16, triton.next_power_of_2(num_splits))

    _decode_gqa_splitk_stage1[(b, kv_heads, num_splits)](
        q, k, v, table, lengths, mid_o, mid_lse, out,
        table.stride(0), max_splits,
        SM_SCALE_LOG2=sm_scale_log2,
        HQ=heads, HK=kv_heads, G=g, G_PAD=g_pad,
        D=dim, PAGE=page, PAGES_PER_TILE=pages_per_tile,
        NUM_SPLITS=num_splits,
        num_warps=num_warps, num_stages=num_stages,
    )
    _decode_splitk_reduce[(b, heads)](
        mid_o, mid_lse, out,
        max_splits,
        HQ=heads, D=dim, NUM_SPLITS=num_splits, SPLIT_PAD=split_pad,
        num_warps=2,
    )
    return out
