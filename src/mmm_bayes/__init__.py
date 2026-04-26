"""Marketing Mix Modeling — adstock + Hill saturation + hierarchical Bayes."""
__version__ = "0.1.0"

CHANNELS = ["tv", "digital", "radio", "print", "ooh"]
SPEND_COLS = [f"channel_spend_{c}" for c in CHANNELS]
