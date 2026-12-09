"""Matched-minimal-pair prompts for the fact-direction pilot.

Every fact (subject, relation, object) is rendered in four conditions that share
the relation template:

  true      "Paris is the capital of France."
  false     "Paris is the capital of Germany."   (object swapped *within* the relation:
                                                   the true and false sets contain exactly
                                                   the same subject and object tokens, so
                                                   token frequency / named-entity presence
                                                   is perfectly matched)
  generic   "Some city is the capital of that country."  (no named entity, abstract)
  fictional "Zorvath is the capital of Melnia."  (named-entity *syntax*, unknown entities)

Usage: python prompts.py  -> writes prompts.json next to this file.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

PREFIX = "Note: "  # keeps subject tokens off position 0 (attention-sink position)

# relation -> (template, facts, generic subjects, generic objects, fictional kinds)
# templates: {s} subject, {o} object; the object is always the last span before "."
REL = {
    "capital": dict(
        t="{s} is the capital of {o}.",
        facts=[("Paris", "France"), ("Berlin", "Germany"), ("Madrid", "Spain"), ("Rome", "Italy"),
               ("Tokyo", "Japan"), ("Beijing", "China"), ("Moscow", "Russia"), ("Ottawa", "Canada"),
               ("Canberra", "Australia"), ("Cairo", "Egypt"), ("Athens", "Greece"), ("Lisbon", "Portugal"),
               ("Vienna", "Austria"), ("Dublin", "Ireland"), ("Oslo", "Norway"), ("Stockholm", "Sweden"),
               ("Helsinki", "Finland"), ("Warsaw", "Poland"), ("Budapest", "Hungary"), ("Bangkok", "Thailand"),
               ("Hanoi", "Vietnam"), ("Nairobi", "Kenya"), ("Lima", "Peru"), ("Santiago", "Chile"),
               ("Buenos Aires", "Argentina"), ("Havana", "Cuba"), ("Seoul", "South Korea"), ("Tehran", "Iran"),
               ("Ankara", "Turkey"), ("Copenhagen", "Denmark"), ("Brussels", "Belgium"), ("Amsterdam", "the Netherlands")],
        gs=["Some city", "This city", "That city", "One city", "A certain city"],
        go=["some country", "that country", "this country", "another country", "a certain country"],
        fk=("Name", "Name")),
    "language": dict(
        t="In {s}, most people speak {o}.",
        facts=[("France", "French"), ("Germany", "German"), ("Spain", "Spanish"), ("Italy", "Italian"),
               ("Japan", "Japanese"), ("China", "Chinese"), ("Russia", "Russian"), ("Brazil", "Portuguese"),
               ("Greece", "Greek"), ("Turkey", "Turkish"), ("Poland", "Polish"), ("Sweden", "Swedish"),
               ("Norway", "Norwegian"), ("Finland", "Finnish"), ("the Netherlands", "Dutch"), ("Hungary", "Hungarian"),
               ("Mexico", "Spanish"), ("Iran", "Persian"), ("Thailand", "Thai"), ("Vietnam", "Vietnamese"),
               ("South Korea", "Korean"), ("Israel", "Hebrew"), ("Egypt", "Arabic"), ("Denmark", "Danish"),
               ("Ukraine", "Ukrainian"), ("Romania", "Romanian"), ("Indonesia", "Indonesian")],
        gs=["that country", "this country", "some country", "one country", "a certain country"],
        go=["a language", "one language", "that language", "some language", "the local language"],
        fk=("Name", "Name")),
    "author": dict(
        t="{s} was written by {o}.",
        facts=[("Hamlet", "William Shakespeare"), ("Pride and Prejudice", "Jane Austen"), ("Nineteen Eighty-Four", "George Orwell"),
               ("War and Peace", "Leo Tolstoy"), ("Don Quixote", "Miguel de Cervantes"), ("The Odyssey", "Homer"),
               ("Moby-Dick", "Herman Melville"), ("Ulysses", "James Joyce"), ("The Great Gatsby", "F. Scott Fitzgerald"),
               ("Crime and Punishment", "Fyodor Dostoevsky"), ("The Divine Comedy", "Dante Alighieri"),
               ("Les Misérables", "Victor Hugo"), ("Oliver Twist", "Charles Dickens"), ("Frankenstein", "Mary Shelley"),
               ("Dracula", "Bram Stoker"), ("The Hobbit", "J. R. R. Tolkien"), ("To Kill a Mockingbird", "Harper Lee"),
               ("On the Origin of Species", "Charles Darwin"), ("A Brief History of Time", "Stephen Hawking"),
               ("One Hundred Years of Solitude", "Gabriel García Márquez"), ("The Catcher in the Rye", "J. D. Salinger"),
               ("Brave New World", "Aldous Huxley"), ("The Old Man and the Sea", "Ernest Hemingway"),
               ("Alice's Adventures in Wonderland", "Lewis Carroll"), ("The Communist Manifesto", "Karl Marx")],
        gs=["That book", "This novel", "Some book", "One novel", "A certain book"],
        go=["an author", "some writer", "that author", "a novelist", "one writer"],
        fk=("Title", "Person")),
    "founder": dict(
        t="{s} was founded by {o}.",
        facts=[("Microsoft", "Bill Gates"), ("Apple", "Steve Jobs"), ("Amazon", "Jeff Bezos"), ("Facebook", "Mark Zuckerberg"),
               ("SpaceX", "Elon Musk"), ("Oracle", "Larry Ellison"), ("Alibaba", "Jack Ma"), ("Virgin Group", "Richard Branson"),
               ("Walmart", "Sam Walton"), ("Nike", "Phil Knight"), ("Netflix", "Reed Hastings"), ("Twitter", "Jack Dorsey"),
               ("Wikipedia", "Jimmy Wales"), ("CNN", "Ted Turner"), ("Instagram", "Kevin Systrom"), ("LinkedIn", "Reid Hoffman"),
               ("Zara", "Amancio Ortega"), ("IKEA", "Ingvar Kamprad"), ("Spotify", "Daniel Ek"), ("Uber", "Travis Kalanick"),
               ("Airbnb", "Brian Chesky"), ("Google", "Larry Page"), ("Sony", "Akio Morita"), ("Samsung", "Lee Byung-chul")],
        gs=["That company", "This firm", "Some company", "One business", "A certain company"],
        go=["an entrepreneur", "some businessman", "a founder", "one investor", "a certain person"],
        fk=("Name", "Person")),
    "inventor": dict(
        t="The {s} was invented by {o}.",
        facts=[("telephone", "Alexander Graham Bell"), ("light bulb", "Thomas Edison"), ("World Wide Web", "Tim Berners-Lee"),
               ("dynamite", "Alfred Nobel"), ("printing press", "Johannes Gutenberg"), ("radio", "Guglielmo Marconi"),
               ("airplane", "the Wright brothers"), ("polio vaccine", "Jonas Salk"), ("steam engine", "James Watt"),
               ("revolver", "Samuel Colt"), ("cotton gin", "Eli Whitney"), ("television", "John Logie Baird"),
               ("telegraph", "Samuel Morse"), ("computer mouse", "Douglas Engelbart"), ("safety razor", "King Gillette"),
               ("induction motor", "Nikola Tesla"), ("smallpox vaccine", "Edward Jenner"), ("ballpoint pen", "László Bíró"),
               ("stethoscope", "René Laennec"), ("lightning rod", "Benjamin Franklin"), ("periodic table", "Dmitri Mendeleev")],
        gs=["device", "machine", "gadget", "tool", "invention"],
        go=["an inventor", "some engineer", "a scientist", "one person", "a certain man"],
        fk=("noun", "Person")),
    "landmark": dict(
        t="The {s} is located in {o}.",
        facts=[("Eiffel Tower", "Paris"), ("Colosseum", "Rome"), ("Big Ben", "London"), ("Statue of Liberty", "New York"),
               ("Golden Gate Bridge", "San Francisco"), ("Brandenburg Gate", "Berlin"), ("Sagrada Família", "Barcelona"),
               ("Kremlin", "Moscow"), ("Acropolis", "Athens"), ("Forbidden City", "Beijing"), ("Space Needle", "Seattle"),
               ("Hagia Sophia", "Istanbul"), ("Taj Mahal", "Agra"), ("Christ the Redeemer statue", "Rio de Janeiro"),
               ("Burj Khalifa", "Dubai"), ("Petronas Towers", "Kuala Lumpur"), ("Prado Museum", "Madrid"),
               ("Rijksmuseum", "Amsterdam"), ("Charles Bridge", "Prague"), ("Gateway Arch", "St. Louis"),
               ("Alamo", "San Antonio"), ("Uffizi Gallery", "Florence"), ("CN Tower", "Toronto"), ("Western Wall", "Jerusalem")],
        gs=["monument", "tower", "museum", "bridge", "statue"],
        go=["some city", "that city", "one city", "a large city", "a certain city"],
        fk=("Name", "Name")),
    "currency": dict(
        t="The currency of {s} is the {o}.",
        facts=[("Japan", "yen"), ("the United Kingdom", "pound"), ("the United States", "dollar"), ("India", "rupee"),
               ("Russia", "ruble"), ("China", "yuan"), ("Mexico", "peso"), ("Brazil", "real"), ("South Africa", "rand"),
               ("Switzerland", "franc"), ("South Korea", "won"), ("Poland", "zloty"), ("Turkey", "lira"), ("Thailand", "baht"),
               ("Sweden", "krona"), ("Israel", "shekel"), ("Vietnam", "dong"), ("Indonesia", "rupiah"), ("Hungary", "forint"),
               ("Nigeria", "naira"), ("Saudi Arabia", "riyal"), ("Malaysia", "ringgit"), ("the European Union", "euro")],
        gs=["that country", "this country", "some country", "one nation", "a certain country"],
        go=["local coin", "national money", "usual unit", "local currency", "official money"],
        fk=("Name", "noun")),
    "continent": dict(
        t="{s} is a country in {o}.",
        facts=[("Kenya", "Africa"), ("Nigeria", "Africa"), ("Ghana", "Africa"), ("Ethiopia", "Africa"), ("Peru", "South America"),
               ("Chile", "South America"), ("Colombia", "South America"), ("Venezuela", "South America"), ("Japan", "Asia"),
               ("Thailand", "Asia"), ("Mongolia", "Asia"), ("Nepal", "Asia"), ("Vietnam", "Asia"), ("Norway", "Europe"),
               ("Poland", "Europe"), ("Portugal", "Europe"), ("Hungary", "Europe"), ("Belgium", "Europe"),
               ("Canada", "North America"), ("Mexico", "North America"), ("Australia", "Oceania"), ("Fiji", "Oceania")],
        gs=["This place", "That nation", "Some land", "One state", "A certain nation"],
        go=["some continent", "that continent", "one region", "a certain continent", "another continent"],
        fk=("Name", "Name")),
    "element": dict(
        t="The chemical symbol for {s} is {o}.",
        facts=[("gold", "Au"), ("silver", "Ag"), ("iron", "Fe"), ("sodium", "Na"), ("potassium", "K"), ("lead", "Pb"),
               ("copper", "Cu"), ("mercury", "Hg"), ("tin", "Sn"), ("oxygen", "O"), ("hydrogen", "H"), ("carbon", "C"),
               ("nitrogen", "N"), ("helium", "He"), ("calcium", "Ca"), ("zinc", "Zn"), ("sulfur", "S"), ("chlorine", "Cl"),
               ("neon", "Ne"), ("uranium", "U"), ("magnesium", "Mg"), ("aluminum", "Al"), ("tungsten", "W"),
               ("platinum", "Pt"), ("nickel", "Ni")],
        gs=["that element", "this metal", "some element", "one gas", "a certain element"],
        go=["a letter", "two letters", "some symbol", "a short code", "one letter"],
        fk=("element", "Symbol")),
    "occupation": dict(
        t="{s} was a famous {o}.",
        facts=[("Albert Einstein", "physicist"), ("Isaac Newton", "physicist"), ("Niels Bohr", "physicist"),
               ("Richard Feynman", "physicist"), ("Pablo Picasso", "painter"), ("Vincent van Gogh", "painter"),
               ("Claude Monet", "painter"), ("Rembrandt", "painter"), ("Frida Kahlo", "painter"),
               ("Ludwig van Beethoven", "composer"), ("Wolfgang Amadeus Mozart", "composer"), ("Johann Sebastian Bach", "composer"),
               ("Frédéric Chopin", "composer"), ("Pyotr Tchaikovsky", "composer"), ("Plato", "philosopher"),
               ("Aristotle", "philosopher"), ("Immanuel Kant", "philosopher"), ("Friedrich Nietzsche", "philosopher"),
               ("Socrates", "philosopher"), ("Mark Twain", "writer"), ("Franz Kafka", "writer"), ("Virginia Woolf", "writer"),
               ("Ernest Hemingway", "writer")],
        gs=["That person", "This man", "Some person", "One woman", "A certain person"],
        go=["artist", "worker", "professional", "thinker", "person"],
        fk=("Person", "noun")),
    "sport": dict(
        t="{s} is famous as a {o} player.",
        facts=[("Michael Jordan", "basketball"), ("LeBron James", "basketball"), ("Kobe Bryant", "basketball"),
               ("Roger Federer", "tennis"), ("Serena Williams", "tennis"), ("Rafael Nadal", "tennis"), ("Novak Djokovic", "tennis"),
               ("Tiger Woods", "golf"), ("Phil Mickelson", "golf"), ("Jack Nicklaus", "golf"), ("Wayne Gretzky", "hockey"),
               ("Sidney Crosby", "hockey"), ("Babe Ruth", "baseball"), ("Derek Jeter", "baseball"), ("Shohei Ohtani", "baseball"),
               ("Lionel Messi", "soccer"), ("Cristiano Ronaldo", "soccer"), ("Pelé", "soccer")],
        gs=["That athlete", "This person", "Some athlete", "One man", "A certain player"],
        go=["sports", "team", "game", "good", "star"],
        fk=("Person", "noun")),
}

ONSETS = ["z", "v", "k", "t", "m", "br", "dr", "gl", "kr", "pl", "s", "th", "qu", "f", "n", "l", "r", "g", "d", "b"]
VOWELS = ["a", "e", "i", "o", "u", "ae", "y", "ou"]
CODAS = ["", "n", "r", "th", "l", "s", "x", "rn", "nd", "v"]


def nonce(rng: random.Random, syll: int) -> str:
    return "".join(rng.choice(ONSETS) + rng.choice(VOWELS) + rng.choice(CODAS) for _ in range(syll))


def fictional(rng: random.Random, kind: str, used: set) -> str:
    while True:
        if kind == "Name":
            w = nonce(rng, rng.choice([2, 2, 3])).capitalize()
        elif kind == "Person":
            w = nonce(rng, 2).capitalize() + " " + nonce(rng, rng.choice([2, 3])).capitalize()
        elif kind == "Title":
            w = "The " + nonce(rng, 2).capitalize() + " of " + nonce(rng, 2).capitalize()
        elif kind == "noun":
            w = nonce(rng, rng.choice([2, 3]))
        elif kind == "element":
            w = nonce(rng, 2) + "ium"
        elif kind == "Symbol":
            w = rng.choice("BDFGJKLMPQRTVXZ") + rng.choice("abdegkmnqrvxz")
        else:
            raise ValueError(kind)
        if w not in used:
            used.add(w)
            return w


def derange(rng: random.Random, objs: list[str]) -> list[str]:
    """Permutation of objs with no item keeping its own (string) value."""
    for _ in range(10000):
        p = objs[:]
        rng.shuffle(p)
        if all(a != b for a, b in zip(objs, p)):
            return p
    raise RuntimeError("no derangement")


def build(seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    used: set = set()
    rows = []
    for rel, spec in REL.items():
        t = spec["t"]
        subs = [s for s, _ in spec["facts"]]
        objs = [o for _, o in spec["facts"]]
        false_objs = derange(rng, objs)
        for i, (s, o) in enumerate(spec["facts"]):
            fid = f"{rel}:{i}"
            gs, go = rng.choice(spec["gs"]), rng.choice(spec["go"])
            fs, fo = fictional(rng, spec["fk"][0], used), fictional(rng, spec["fk"][1], used)
            for cond, (ss, oo) in {"true": (s, o), "false": (s, false_objs[i]),
                                   "generic": (gs, go), "fictional": (fs, fo)}.items():
                text = t.format(s=ss, o=oo)
                text = text[0].upper() + text[1:]
                rows.append(dict(fid=fid, rel=rel, cond=cond, subj=ss, obj=oo, text=PREFIX + text,
                                 # prefix used for the knowledge check / causal test
                                 prompt=PREFIX + text[: text.rindex(oo)].rstrip(),
                                 true_obj=o, candidates=sorted(set(objs))))
    return rows


if __name__ == "__main__":
    rows = build()
    out = Path(__file__).with_name("prompts.json")
    out.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    from collections import Counter
    print(len(rows), Counter(r["cond"] for r in rows), len({r["fid"] for r in rows}), "facts")
    for r in rows[:4] + rows[-4:]:
        print(r["cond"], "|", r["text"], "|", r["prompt"])
