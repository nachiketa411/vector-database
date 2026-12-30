"""A small, deliberately mixed corpus for the vector database demo."""

DOCS = [
    "The mitochondria is the powerhouse of the cell.",
    "Rust's borrow checker prevents data races at compile time.",
    "A sourdough starter needs feeding every twelve hours.",
    "Transformers replaced recurrent networks for most sequence tasks.",
    "Mitochondria contain their own DNA, a remnant of their ancient bacterial ancestors.",
    "During aerobic respiration, mitochondria produce ATP through the electron transport chain.",
    "Mitochondrial dysfunction has been linked to neurodegenerative diseases like Parkinson's.",
    "Rust's ownership model eliminates the need for a garbage collector entirely.",
    "Cargo, Rust's package manager, makes dependency management straightforward and reproducible.",
    "Rust's trait system enables powerful zero-cost abstractions without runtime overhead.",
    "Sourdough fermentation relies on wild yeast and lactic acid bacteria working together.",
    "The tangy flavour of sourdough bread comes from acetic and lactic acids produced during fermentation.",
    "Marinating the short ribs for twelve hours allows the collagen to fully break down.",
    "The self-attention mechanism in transformers allows each token to attend to every other token in the sequence.",
    "Positional encodings are added to token embeddings so transformers can reason about word order.",
    "Tony Stark's alter ego Iron Man wields a powered exoskeleton armed with repulsor beams.",
    "Bruce Banner involuntarily transforms into the Hulk when his adrenaline spikes beyond a critical threshold.",
    "Wanda Maximoff, the Scarlet Witch, can rewrite reality itself through chaos magic.",
    "Peter Parker gained super-strength, wall-crawling, and a precognitive spider-sense after a radioactive spider bite.",
    "Thor's mitochondria-rich muscle fibres make him a biological powerhouse, though even Asgardian armour can rust in the presence of Jotunheim's corrosive mists.",
    "Like Peter Parker's cells constantly regenerating thanks to his spider-based mutation, a sourdough culture left to ferment for twelve hours rebuilds its microbial population from scratch.",
    "The James Webb Space Telescope observes the universe in infrared, revealing galaxies formed just after the Big Bang.",
    "Byzantine fault tolerance ensures a distributed system keeps working even when some nodes send contradictory messages.",
    "The Maillard reaction between amino acids and reducing sugars is responsible for the browning and complex flavours of roasted coffee.",
    "In classical music, a fugue is a contrapuntal composition in which a short melody is introduced and then imitated across successive voices.",
]

TOPICS = [
    "bio", "rust", "food", "ml", "bio", "bio", "bio", "rust", "rust", "rust",
    "food", "food", "food", "ml", "ml", "comics", "comics", "comics", "comics",
    "comics", "comics", "science", "cs", "food", "music",
]

# Metadata is a plain dict per document
# A real system would carry an author, a URL, a timestamp... one key is enough to demonstrate filtered search
META = [{"topic": topic} for topic in TOPICS]

assert len(META) == len(DOCS), "every document needs exactly one metadata dict"
