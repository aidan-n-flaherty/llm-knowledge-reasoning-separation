"""Generate controlled facts and reasoning problems with reproducible splits."""

import random
from dataclasses import dataclass, asdict


RELATIONS = ("capital", "founder", "export", "symbol")
TEMPLATES = (
    "what is the {relation} of {entity} ?",
    "which {relation} does {entity} have ?",
    "{entity} has which {relation} ?",
)


@dataclass(frozen=True)
class Example:
    question: str
    answer: str
    fact_id: str = ""


def fact_examples(entity, relation, answer, templates):
    return [Example(TEMPLATES[i].format(entity=entity, relation=relation),
                    answer, f"{entity}:{relation}") for i in templates]


def make_data(seed, entities, reasoning_count):
    rng = random.Random(seed)
    facts, paraphrases, new_facts, unknown, edits, retention = [], [], [], [], [], []
    new_test, edit_test, old_edit_test = [], [], []
    values = [f"value{i:03d}" for i in range(max(8, entities // 2))]
    # Every entity and relation occurs in training. Hold out one association per entity.
    for i in range(entities):
        entity = f"entity{i:04d}"
        held_relation = RELATIONS[i % len(RELATIONS)]
        for j, relation in enumerate(RELATIONS):
            answer = rng.choice(values)
            held_template = (i + j) % len(TEMPLATES)
            train_templates = [k for k in range(len(TEMPLATES)) if k != held_template]
            train = fact_examples(entity, relation, answer, train_templates)
            test = fact_examples(entity, relation, answer, [held_template])
            if relation == held_relation:
                if (i // len(RELATIONS)) % 2 == 0:
                    new_facts.extend(train)
                    new_test.extend(test)
                else:
                    unknown.extend(test)
                continue
            facts.extend(train)
            paraphrases.extend(test)
            # Edit one known association for a subset of entities.
            if i % 8 == 0 and relation == RELATIONS[(i + 1) % len(RELATIONS)]:
                replacement = rng.choice([v for v in values if v != answer])
                old_edit_test.extend(test)
                edits.extend(fact_examples(entity, relation, replacement, train_templates))
                edit_test.extend(fact_examples(entity, relation, replacement, [held_template]))
            else:
                retention.extend(test)

    # Each unordered operand pair belongs to exactly one split.
    pairs = [(a, b) for a in range(30) for b in range(a, 30)]
    rng.shuffle(pairs)
    boundary = int(len(pairs) * 0.8)

    def reasoning(pool):
        examples = []
        for a, b in pool:
            examples.append(Example(f"what is {a} plus {b} ?", str(a + b)))
            examples.append(Example(f"what is {b} plus {a} ?", str(a + b)))
            if a != b:
                examples.append(Example(f"which is larger {a} or {b} ?", str(b)))
                examples.append(Example(f"which is smaller {b} or {a} ?", str(a)))
        examples = list(dict.fromkeys(examples))
        rng.shuffle(examples)
        return examples

    reasoning_train = reasoning(pairs[:boundary])[:reasoning_count]
    reasoning_test = reasoning(pairs[boundary:])
    return dict(facts=facts, paraphrases=paraphrases, reasoning_train=reasoning_train,
                reasoning_test=reasoning_test, new_facts=new_facts, new_test=new_test,
                unknown=unknown, edits=edits, edit_test=edit_test,
                old_edit_test=old_edit_test, retention=retention)


class Tokenizer:
    """Small word-level vocabulary; every target is a single token."""

    def __init__(self, words):
        self.words = list(words)
        self.ids = {word: i for i, word in enumerate(self.words)}
        self.pad = self.ids["<pad>"]
        self.bos = self.ids["<bos>"]
        self.answer = self.ids["<answer>"]
        self.refusal = self.ids["unknown"]

    @classmethod
    def create(cls, entities):
        # Define the vocabulary from the generator's schema, not held-out examples.
        words = {"what", "is", "the", "of", "which", "does", "have", "has", "?",
                 "plus", "larger", "smaller", "or", "unknown", *RELATIONS}
        words.update(str(i) for i in range(59))
        words.update(f"entity{i:04d}" for i in range(entities))
        words.update(f"value{i:03d}" for i in range(max(8, entities // 2)))
        return cls(["<pad>", "<bos>", "<answer>"] + sorted(words))

    def encode(self, question):
        return [self.bos] + [self.ids[w] for w in question.split()] + [self.answer]


def serialize(data):
    return {name: [asdict(example) for example in examples]
            for name, examples in data.items()}
