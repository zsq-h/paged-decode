import importlib.util
import json

import pytest
import torch
import torch.nn.functional as F

from engine.attention import FlashDecode, reference_attention


@pytest.mark.parametrize("backend", ["reference", "triton", "triton-wide", "triton-flash", "flashinfer"])
def test_shuffled_pages_and_poisoned_tail(backend):
    if backend != "reference" and not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    if backend == "flashinfer" and importlib.util.find_spec("flashinfer") is None:
        pytest.skip("FlashInfer optional dependency missing")
    device = "cpu" if backend == "reference" else "cuda"
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    torch.manual_seed(11)
    lengths = [1, 15, 16, 17, 31, 32, 33, 129]
    sizes = [(n+15)//16 for n in lengths]
    ids = torch.randperm(sum(sizes)).tolist()
    pages = []
    for count in sizes:
        pages.append(ids[:count])
        ids = ids[count:]
    table = torch.tensor([row + [0] * (max(sizes)-len(row)) for row in pages],
                         device=device, dtype=torch.int32)
    lens = torch.tensor(lengths, device=device, dtype=torch.int32)
    q = torch.randn(len(lengths), 14, 64, device=device, dtype=dtype)
    k = torch.full((sum(sizes), 16, 2, 64), 1e3, device=device, dtype=dtype)
    v = torch.full_like(k, -1e3)
    expected = []
    for i, n in enumerate(lengths):
        keys = torch.randn(n, 2, 64, device=device, dtype=dtype)
        vals = torch.randn_like(keys)
        pos = torch.arange(n, device=device)
        k[table[i, pos//16].long(), pos%16] = keys
        v[table[i, pos//16].long(), pos%16] = vals
        kk = keys.repeat_interleave(7, 1).transpose(0, 1).float()
        vv = vals.repeat_interleave(7, 1).transpose(0, 1).float()
        expected.append(F.scaled_dot_product_attention(q[i, :, None].float(), kk, vv,
                                                      is_causal=False).squeeze(1))
    if backend == "flashinfer":
        flash = FlashDecode(device)
        flash.plan(pages, lengths, 16, 14, 2, 64, dtype)
        actual = flash.run(q, k, v)
    elif backend == "triton-flash":
        from kernels.paged_decode import paged_attention_flash
        actual = paged_attention_flash(q, k, v, table, lens)
    elif backend in ("triton", "triton-wide"):
        from kernels.paged_decode import paged_attention
        actual = paged_attention(q, k, v, table, lens, pages_per_tile=4 if backend=="triton-wide" else 1)
    else:
        actual = reference_attention(q, k, v, table, lens)
    assert torch.isfinite(actual).all()
    reference = torch.stack(expected)
    if dtype == torch.bfloat16:
        from bench.precision import FROZEN, errors, within_limits
        limits = json.loads(FROZEN.read_text(encoding="utf8"))
        measured = errors(actual, reference)
        assert within_limits(measured, limits), measured
    else:
        torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("ppt", [1, 2, 4])
def test_7b_splitk_poison_and_static_output(ppt):
    from bench.precision import FROZEN, errors, within_limits, make_case
    from kernels.paged_decode import paged_attention_flash
    q,k,v,table,lens,_,ref = make_case([1,16,17,65,127,511,1024,2048], 917, 28,4,128)
    mid = torch.full((8,28,8,128), float("nan"), device=q.device)
    lse = torch.full((8,28,8), float("inf"), device=q.device)
    out = torch.empty_like(q)
    result = paged_attention_flash(q,k,v,table,lens,pages_per_tile=ppt,num_splits=8,mid_o=mid,mid_lse=lse,out=out)
    assert out.data_ptr() == result.data_ptr()
    measured = errors(result, ref)
    assert within_limits(measured, json.loads(FROZEN.read_text())), measured


@pytest.mark.skipif(not torch.cuda.is_available() or importlib.util.find_spec("flashinfer") is None,
                    reason="CUDA and FlashInfer required")
def test_flashinfer_graph_replanned_lengths():
    from bench.precision import FROZEN, errors, within_limits, make_case
    lengths = [31, 2048]
    q,k,v,table,_,_,ref = make_case(lengths, 134, 28,4,128)
    flash = FlashDecode("cuda",2,128)
    flash.plan([[0],[0]],[1,1],16,28,4,128,q.dtype)
    flash.run(q,k,v)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = flash.run(q,k,v)
    flash.plan(table.tolist(),lengths,16,28,4,128,q.dtype)
    g.replay()
    measured = errors(out, ref)
    assert within_limits(measured, json.loads(FROZEN.read_text())), measured


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("hk,dim", [(2,64),(4,128)])
def test_fused_write_strided_slot_vectors(hk, dim):
    from kernels.paged_decode import write_kv_paged
    k,v = torch.randn(2,4,hk,dim,device="cuda",dtype=torch.bfloat16)
    phys,off = torch.tensor([[4,15],[1,0],[4,0],[2,3]],device="cuda").unbind(1)
    ref = torch.full((2,6,16,hk,dim),-8.,dtype=k.dtype,device=k.device)
    got = ref.clone()
    ref[0,phys,off],ref[1,phys,off] = k,v
    write_kv_paged(k,v,got[0],got[1],phys,off)
    assert torch.equal(ref,got)

