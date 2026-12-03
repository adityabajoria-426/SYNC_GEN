"""Pinned public checkpoint identities and generation prompts."""

MODELS = {
    "NORMAL": (
        "chimbiwide/cxr-normal-dreambooth",
        "88dd0073a1c6d4946d2879a3162cb35abe5faf3b",
        "A chest xray of healthy normal lungs, clear lung fields",
    ),
    "PNEUMONIA": (
        "chimbiwide/cxr-pneumonia-dreambooth",
        "10cf4054a5ddbdde0d7027153874a71cdf1915d9",
        "A chest xray showing pneumonia infection, lung opacity",
    ),
}
PRESETS = {"fast": 12, "balanced": 20, "reference": 50}
