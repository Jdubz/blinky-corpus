"""Scoring a detector run against the corpus labels (onset tracking, drum metrics, rhythm),
and loading those labels. Pure standard library: blinky-server's validation suite and
blinky-firmware's corpus gate import the same code, so both score the same way.

Two modules need numpy and are never imported here: `adtof_refine` (ADTOF's activations re-decided into
training labels; scripts/adtof_post.py, scripts/drum_suspect.py and blinky_time's ml-training use it) and
`section_seeds` (the reviewer's seed section markers; scripts/section_seeds.py). `sections` (the owner's
reviewed section markers, for studies) is standard library."""
