def ceil_pages(tokens, size):
    return (tokens + size - 1) // size


class PagePool:
    """Single-stream allocator. Quota is promised on admission, pages on write."""

    def __init__(self, capacity, size=16, fixed_tokens=None):
        if capacity <= 0 or size <= 0 or (fixed_tokens is not None and fixed_tokens <= 0):
            raise ValueError("pool dimensions must be positive")
        self.capacity = capacity
        self.size = size
        self.fixed = ceil_pages(fixed_tokens, size) if fixed_tokens else 0
        if self.fixed > capacity:
            raise ValueError("fixed slot cannot fit in page pool")
        self.free = list(reversed(range(capacity)))
        self.quotas = {}
        self.promised = 0
        # Fixed slots always own an aligned contiguous range.
        self.groups = list(reversed(range(0, capacity - self.fixed + 1, self.fixed))) if self.fixed else []

    def cost(self, req):
        return ceil_pages(len(req.prompt) + req.max_new, self.size)

    def admit(self, req):
        if req.id in self.quotas:
            raise ValueError("duplicate page reservation")
        cost = self.cost(req)
        if self.promised + cost > self.capacity or (self.fixed and not self.groups):
            return False
        if self.fixed:
            if cost > self.fixed:
                raise ValueError("request exceeds a fixed slot")
            start = self.groups.pop()
            req.pages.extend(range(start, start + self.fixed))
        self.quotas[req.id] = cost
        self.promised += cost
        return True

    @property
    def free_count(self):
        if self.fixed:
            return self.capacity - len(self.quotas) * self.fixed
        return len(self.free)

    def reserve_slots(self, req, n):
        if n <= 0:
            raise ValueError("slot count must be positive")
        needed = ceil_pages(req.cached + n, self.size)
        if needed > self.quotas[req.id]:
            raise MemoryError("request exceeds its admitted quota")
        extra = max(0, needed - len(req.pages))
        if extra > self.free_count:
            raise MemoryError("page pool exhausted")
        req.pages.extend(self.free.pop() for _ in range(extra))
        return [(req.pages[t // self.size], t % self.size) for t in range(req.cached, req.cached + n)]

    def release(self, req):
        cost = self.quotas.pop(req.id, None)
        if cost is None:
            return False
        self.promised -= cost
        if self.fixed:
            self.groups.append(req.pages[0])
        else:
            self.free.extend(reversed(req.pages))
        req.pages.clear()
        return True

