import math
import time

from .pool import PagePool


class Scheduler:
    """One tick admits ready work, prefills it, then decodes one token per live request."""

    def __init__(self, model, pool: PagePool, max_active, max_length, eos=(), static=False,
                 clock=None, trace=True):
        if max_active < 1 or max_length < 1:
            raise ValueError("invalid scheduler dimensions")
        self.model, self.pool = model, pool
        self.max_active, self.max_length = max_active, max_length
        self.eos, self.static = set(eos), static
        start = time.perf_counter()
        self.clock = clock if clock is not None else lambda: time.perf_counter() - start
        self.waiting, self.active, self.requests = [], [], {}
        self.trace = [] if trace else None
        self.steps = 0
        self.peak_pages = self.peak_valid_tokens = self.peak_promised = self.peak_waiting = 0
        self.used_slot_samples = self.allocated_slot_samples = 0

    def submit(self, req):
        if req.id in self.requests or req.status != "new":
            raise ValueError("duplicate request")
        if not req.prompt or req.max_new <= 0 or not math.isfinite(req.arrival) or req.arrival < 0:
            raise ValueError("invalid prompt, output budget or arrival")
        if len(req.prompt) + req.max_new > self.max_length or self.pool.cost(req) > self.pool.capacity:
            raise ValueError("request exceeds supported capacity")
        self.requests[req.id] = req
        req.status = "waiting"
        self.waiting.append(req)
        self.waiting.sort(key=lambda item: item.arrival)

    def _finish(self, req, status):
        if req.status == "active":
            self.active.remove(req)
            self._record("release", req)
            self.pool.release(req)
        else:
            self.waiting.remove(req)
        req.status = status

    def cancel(self, request_id):
        req = self.requests.get(request_id)
        if not req or req.status not in ("waiting", "active"):
            return False
        self._finish(req, "cancelled")
        return True

    def _record(self, event, req):
        if self.trace is not None:
            self.trace.append(dict(step=self.steps, event=event, id=req.id, cached=req.cached,
                                   pages=req.pages.copy(), active=[r.id for r in self.active],
                                   time=self.clock()))

    def _emit(self, req, token, at):
        req.output.append(token)
        req.times.append(at)
        pages = self.pool.capacity - self.pool.free_count
        valid = sum(r.cached for r in self.active)
        self.peak_pages = max(self.peak_pages, pages)
        self.peak_valid_tokens = max(self.peak_valid_tokens, valid)
        self.peak_promised = max(self.peak_promised, self.pool.promised)
        self.used_slot_samples += valid
        self.allocated_slot_samples += pages * self.pool.size
        self._record("token", req)
        if token in self.eos:
            self._finish(req, "eos")
        elif len(req.output) == req.max_new:
            self._finish(req, "length")

    def tick(self):
        self.steps += 1
        ready_at = self.clock()
        self.peak_waiting = max(self.peak_waiting, sum(r.arrival <= ready_at for r in self.waiting))
        # The initial cohort follows the same rule in all policies.
        slots = self.max_active - len(self.active)
        if self.active:
            slots = 0 if self.static else min(slots, 1)
        for _ in range(slots):
            if not self.waiting or self.waiting[0].arrival > ready_at:
                break
            req = self.waiting[0]
            if not self.pool.admit(req):
                break
            self.waiting.pop(0)
            self.active.append(req)
            req.status, req.admitted = "active", self.clock()
            try:
                token = self.model.prefill(req, self.pool)
                self._emit(req, token, self.clock())
            except Exception as exc:
                req.error = str(exc)
                self._finish(req, "failed")
                raise
        batch = self.active.copy()
        if not batch:
            return
        try:
            tokens = self.model.decode(batch, self.pool)
            if len(tokens) != len(batch):
                raise RuntimeError("decode output count differs from active batch")
            at = self.clock()  # Model returns host-visible token IDs.
        except Exception as exc:
            for req in batch:
                req.error = str(exc)
                self._finish(req, "failed")
            raise
        for req, token in zip(batch, tokens):
            self._emit(req, token, at)

    def run(self):
        try:
            while self.active or self.waiting:
                if not self.active:
                    delay = self.waiting[0].arrival - self.clock()
                    if delay > 0:
                        time.sleep(delay)
                self.tick()
        except Exception as exc:
            for req in list(self.active) + list(self.waiting):
                req.error = str(exc)
                self._finish(req, "failed")
            raise
        return list(self.requests.values())

