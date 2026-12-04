import random

import pytest

from engine.pool import PagePool, ceil_pages
from engine.request import Request
from engine.scheduler import Scheduler


class Toy:
    def prefill(self, r, p):
        p.reserve_slots(r, len(r.prompt))
        r.cached = len(r.prompt)
        return r.prompt[-1] + 1

    def decode(self, batch, p):
        for r in batch:
            p.reserve_slots(r, 1)
            r.cached += 1
        return [r.output[-1] + 1 for r in batch]


@pytest.mark.parametrize("n", [1, 15, 16, 17, 31, 32, 33])
def test_slots_and_atomic_failure(n):
    pool = PagePool(7)
    pool.free = [2, 4, 0, 6, 3, 1, 5]
    req = Request("A", tuple(range(n)), 1)
    assert pool.admit(req)
    slots = pool.reserve_slots(req, n)
    memory = {slot: i for i, slot in enumerate(slots)}
    assert [memory[req.pages[i // 16], i % 16] for i in range(n)] == list(range(n))
    assert len(req.pages) == ceil_pages(n, 16)
    req.cached = n
    before = (pool.free.copy(), req.pages.copy(), pool.promised)
    with pytest.raises(MemoryError):
        pool.reserve_slots(req, 99)
    assert (pool.free, req.pages, pool.promised) == before
    original = req.pages.copy()
    assert pool.release(req) and not pool.release(req)
    second = Request("B", req.prompt, 1)
    assert pool.admit(second)
    pool.reserve_slots(second, n)
    assert second.pages == original
    pool.release(second)
    assert pool.free_count == 7 and pool.promised == 0


@pytest.mark.parametrize("static,fixed", [(True, True), (True, False), (False, False)])
def test_arrivals_refill_and_isolation(static, fixed):
    clock = [0.]
    pool = PagePool(6, fixed_tokens=48 if fixed else None)
    s = Scheduler(Toy(), pool, 2, 48, static=static, clock=lambda: clock[0])
    a, b, c = (Request("A", (9,) * 16, 2), Request("B", (20,) * 15, 6),
               Request("C", (4,) * 16, 3, arrival=1))
    for r in (a, b, c):
        s.submit(r)
    s.tick()
    assert a.status == "length" and b.status == "active"
    clock[0] = 1.
    s.tick()
    assert c.status == ("waiting" if static else "active")
    s.run()
    assert b.output == list(range(21, 27)) and c.output == [5, 6, 7]
    a_pages = next(e["pages"] for e in s.trace if e["id"] == "A" and e["event"] == "release")
    c_pages = next(e["pages"] for e in s.trace if e["id"] == "C" and e["event"] == "token")
    if not static:
        assert set(a_pages) & set(c_pages)
    if fixed:
        assert a_pages == list(range(a_pages[0], a_pages[0] + 3))
    assert pool.free_count == pool.capacity


def test_eos_cancel_capacity_and_queue():
    p = PagePool(2)
    s = Scheduler(Toy(), p, 3, 32, eos={9}, clock=lambda: 0.)
    a, b, c = Request("A", (4,) * 16, 6), Request("B", (8,), 8), Request("C", (0,), 1)
    for r in (a, b, c):
        s.submit(r)
    with pytest.raises(ValueError):
        s.submit(Request("too-big", (3,) * 32, 1))
    s.tick()
    assert b.status == c.status == "waiting"
    assert s.cancel("A") and not s.cancel("A")
    s.run()
    assert a.status == "cancelled" and b.output == [9] and b.status == "eos"
    assert c.output == [1] and c.cached == 1
    assert p.promised == 0 and p.free_count == 2


def test_failure_releases_partial_batch():
    class Broken(Toy):
        def decode(self, batch, pool):
            pool.reserve_slots(batch[0], 1)
            raise RuntimeError("test failure")

    p = PagePool(8)
    s = Scheduler(Broken(), p, 2, 48)
    for name in "ABC":
        s.submit(Request(name, (1,) * 16, 4))
    with pytest.raises(RuntimeError, match="test failure"):
        s.run()
    assert {r.status for r in s.requests.values()} == {"failed"}
    assert not s.active and not s.waiting and p.free_count == 8 and p.promised == 0


def test_random_reuse_and_cancellation():
    rng = random.Random(914)
    for _ in range(4):
        now = [0.]
        pool = PagePool(15)
        sched = Scheduler(Toy(), pool, 5, 64, clock=lambda: now[0])
        for i in range(80):
            sched.submit(Request(str(i), (i,) * rng.randint(1,32), rng.randint(1,24),
                                 arrival=rng.randrange(8)))
        while sched.active or sched.waiting:
            now[0] += 1
            sched.tick()
            used = [p for r in sched.active for p in r.pages]
            assert len(set(used)) == len(used)
            assert sorted(used + pool.free) == list(range(pool.capacity))
            assert pool.promised <= pool.capacity
            if sched.active and rng.random() < .3:
                victim = rng.choice(sched.active)
                assert sched.cancel(victim.id) and not sched.cancel(victim.id)
        assert pool.promised == 0 and pool.free_count == 15
        for r in sched.requests.values():
            assert r.output == list(range(r.prompt[-1]+1, r.prompt[-1]+1+len(r.output)))

