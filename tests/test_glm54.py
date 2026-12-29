import unittest
from types import SimpleNamespace
import torch
import hybridinfer
from hybridinfer.backends.vllm_ascend.glm54.mtp import accepted_prefix, verified_decode


class FakeModel:
    """A deterministic target maps token t to t+1; draft may fail at a chosen row."""
    mtp = 7

    def __init__(self, fail):
        self.pages = SimpleNamespace(committed=0, commit=self.commit)
        self.fail = fail
        self.positions = []

    def commit(self, start, count):
        assert self.pages.committed == start
        self.pages.committed += count

    def forward(self, ids, pos, owner, *, prefill=False, verify=False, last_only=True):
        assert owner == 0 and self.pages.committed == pos
        if verify:
            assert len(ids) == 8
        return ids, (ids[-1:] if last_only else ids) + 1

    def draft(self, ids, pos, states, step=0):
        assert len(states) == len(ids)
        if step == 0:
            self.positions.append((pos, len(ids)))
            assert torch.equal(ids, states+1)
        return ids, ids[-1:] + (2 if step == self.fail else 1)


class Glm54(unittest.TestCase):
    def test_factory(self):
        routes = {backend for model, backend in hybridinfer.available_backends() if model == "glm54"}
        self.assertIn("vllm_ascend_model", routes)
        self.assertIn("megakernel_target", routes)
        self.assertNotIn("megakernel", routes)
        with self.assertRaisesRegex(ValueError, "unsupported model/backend"):
            hybridinfer.create({"model": "glm54", "backend": "megakernel"})

    def test_prefix(self):
        for accepted in range(8):
            candidates = torch.arange(7)
            truth = torch.arange(8)
            truth[accepted] = 91
            self.assertEqual(int(accepted_prefix(candidates, truth)), accepted)

    def test_rounds(self):
        for fail in (0, 1, 4, 6, 7):
            for limit in (1, 2, 7, 8, 9, 13, 128):
                w = FakeModel(fail)
                n = 2067
                ids = verified_decode(w, torch.arange(n), limit, 0, w.draft,
                                      lambda a,b: int(accepted_prefix(a,b)))
                self.assertEqual(ids.tolist(), list(range(n, n+limit)))
                self.assertEqual(w.pages.committed, n+limit-1)
                self.assertEqual(w.positions[:2], [(0,2048),(2048,19)])
                self.assertTrue(all(row[2]==fail for row in w.rounds))
                self.assertEqual(sum(x[3] for x in w.rounds), limit-1)
