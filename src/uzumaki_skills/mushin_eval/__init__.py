"""Mushin's end-to-end evaluation: whole short goals played in the simulator, scored on truth.

The middle slot of the harness gets one short goal from the planner ("Open the drawer with the
blue handle.") and a step chooser picks small steps until the goal is done or it reports why it
cannot be. This package plays that loop over a catalogue of scenes that covers every challenge
the chooser must overcome (``suite``), shows the chooser only what a real robot has
(``view``, ``camera``), lets code check and run each step (``loop``), compares choosers on the
very same scenes (``deciders``) and scores them the way Mushin's training plan does
(``score``, ``report``). Run it with ``python -m uzumaki_skills.mushin_eval``; the guide is
``docs/features/mushin-eval.md``.
"""
