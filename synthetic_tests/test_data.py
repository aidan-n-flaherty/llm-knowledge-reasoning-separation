"""Quick checks for dataset construction and memory interventions."""

import unittest

import torch

from model import Llama3Model, LLAMA32_CONFIG_1B
from .data import Tokenizer, make_data
from .experiment import intervene, memory_modules, batchify, loss_for


class SyntheticTests(unittest.TestCase):
    def setUp(self):
        self.data = make_data(0, 16, 64)
        self.tokenizer = Tokenizer.create(16)

    def test_splits(self):
        data = self.data
        self.assertEqual(data, make_data(0, 16, 64))
        questions = lambda name: {ex.question for ex in data[name]}
        ids = lambda name: {ex.fact_id for ex in data[name]}
        self.assertFalse(questions("facts") & questions("paraphrases"))
        self.assertEqual(ids("facts"), ids("paraphrases"))
        self.assertFalse(ids("facts") & ids("new_facts"))
        self.assertFalse(ids("new_facts") & ids("unknown"))
        self.assertFalse(questions("reasoning_train") & questions("reasoning_test"))
        self.assertEqual(ids("edit_test"), ids("old_edit_test"))
        self.assertFalse(ids("edit_test") & ids("retention"))
        for old, new in zip(data["old_edit_test"], data["edit_test"]):
            self.assertEqual(old.question, new.question)
            self.assertNotEqual(old.answer, new.answer)
        for examples in data.values():
            batchify(examples, self.tokenizer, "cpu")

    def test_model_and_interventions(self):
        cfg = dict(LLAMA32_CONFIG_1B)
        cfg.update(emb_dim=32, n_layers=2, n_heads=4, n_kv_groups=2,
                   hidden_dim=64, mem_layers=[1], mem_keys=8, mem_key_dim=16,
                   mem_heads=2, mem_topk=2)
        cfg.update(vocab_size=len(self.tokenizer.words), context_length=64)
        model = Llama3Model(cfg)
        for enabled in (True, False):
            loss = loss_for(model, self.data["facts"][:4], self.tokenizer, "cpu", enabled)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
        weights = [m.values.weight for m in memory_modules(model)]
        originals = [w.detach().clone() for w in weights]
        for kind in ("zero", "shuffle"):
            with intervene(model, kind, 0):
                for w, original in zip(weights, originals):
                    self.assertFalse(torch.equal(w, original))
            for w, original in zip(weights, originals):
                self.assertTrue(torch.equal(w, original))


if __name__ == "__main__":
    unittest.main()
