"""Scoring a detector run against the corpus labels (onset tracking, drum metrics, rhythm),
and loading those labels. Pure standard library: blinky-server's validation suite and
blinky-firmware's corpus gate import the same code, so both score the same way.

One module needs numpy and is never imported here: `adtof_refine` (ADTOF's activations re-decided into
training labels; scripts/adtof_post.py, scripts/drum_suspect.py and blinky_time's ml-training use it)."""
