"""One lazy CUDA Graph per batch bucket. All graph-visible addresses are stable."""
import torch

from .attention import FlashDecode


class DecodeBucket:
    def __init__(self, dec, size):
        self.size = size
        width = dec.max_pages_per_req
        # Pack the five vectors and dense table into one pinned H2D transfer.
        self.host = torch.empty(size*(5+width), dtype=torch.int32, pin_memory=True)
        self.gpu = torch.empty_like(self.host, device=dec.device)
        self.vectors, self.table = self.host[:size*5].view(5,size).numpy(), self.host[size*5:].view(size,width).numpy()
        self.ids, pos, self.phys, self.offset, self.length = self.gpu[:size*5].view(5,size)
        self.positions = pos[:, None]
        self.gtable = self.gpu[size*5:].view(size,width)
        self.tokens = torch.empty(size, device=dec.device, dtype=torch.long)
        self.transfer = torch.cuda.Event()
        self.flash = None
        if dec.backend == "flashinfer":
            self.flash = FlashDecode(dec.device, size, width)
            self.indptr = torch.empty(size+1, dtype=torch.int32, pin_memory=True)
            self.indices = torch.empty(size*width, dtype=torch.int32, pin_memory=True)
            self.last = torch.empty(size, dtype=torch.int32, pin_memory=True)
        self.workspace = {}
        if dec.backend == "triton-flash":
            from kernels.paged_decode import model_split_config
            config = model_split_config(dec.dim,size)
            splits = config["num_splits"]
            shape = (size, dec.hq, splits)
            self.workspace = dict(**config, mid_lse=torch.empty(shape,device=dec.device),
                                  mid_o=torch.empty((*shape,dec.dim),device=dec.device),
                                  out=torch.empty((size,dec.hq,dec.dim),device=dec.device,dtype=dec.dtype))
        self._stage(dec, [], [], [], [])
        def forward():
            logits = dec._forward(self.ids, self.positions, self.phys, self.offset,
                                  self.gtable, self.length, self.flash, self.workspace)
            torch.argmax(logits, dim=-1, out=self.tokens)
            return logits
        # Both warmup and capture use only the private scratch page.
        stream = torch.cuda.Stream(device=dec.device)
        stream.wait_stream(torch.cuda.current_stream(dec.device))
        with torch.cuda.stream(stream):
            forward()
        torch.cuda.current_stream(dec.device).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.logits = forward()

    def _stage(self, dec, inputs, slots, pages, lengths):
        n = len(inputs)
        self.vectors.fill(0)
        self.vectors[2].fill(dec.scratch_page)
        self.vectors[4].fill(1)
        self.table.fill(dec.scratch_page)
        self.vectors[0,:n] = inputs
        for i, ((phys, offset), row, length) in enumerate(zip(slots, pages, lengths)):
            self.vectors[1:,i] = (length-1, phys, offset, length)
            self.table[i,:len(row)] = row
        self.gpu.copy_(self.host, non_blocking=True)
        if self.flash:
            ends, flat, last = self.indptr.numpy(), self.indices.numpy(), self.last.numpy()
            ends[0] = offset = 0
            for i in range(self.size):
                length = int(self.vectors[4,i])
                count = (length+dec.page_size-1)//dec.page_size
                flat[offset:offset+count] = self.table[i,:count]
                offset += count
                ends[i+1] = offset
                last[i] = (length-1)%dec.page_size+1
            self.flash.plan_indices(self.indptr, self.indices[:offset], self.last, dec.hq, dec.hk,
                                    dec.dim, dec.page_size, dec.dtype)
        self.transfer.record()

    def run(self, dec, inputs, slots, pages, lengths, tokens_only):
        self.transfer.synchronize()
        self._stage(dec, inputs, slots, pages, lengths)
        self.graph.replay()
        n = len(inputs)
        return self.tokens[:n].tolist() if tokens_only else self.logits[:n].clone()
