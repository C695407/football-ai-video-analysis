"""Standard tracking export.

Reads a finished run and writes one row per analysis frame already stored in
``tracks.jsonl``. Coordinates are shifted to the pitch center when both meter
values exist. The export does not resample to 10 FPS, does not invent missing
frames, and does not rewrite the source artifacts.
"""
