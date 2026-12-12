"""Reproduction and analysis tools for GraspVLA.

Standalone helpers that drive the serving pipeline and score / visualise its output.
They are intentionally kept outside :mod:`vla_network.scripts` so that the library
entrypoints (train / serve / offline_test) stay free of matplotlib-style tooling.

Modules
-------
compare_with_reference
    Replay the recorded request/response pair against a live server, measure latency,
    and score bbox / goal / action agreement.
visualize_inference
    Render the comparison report into figures under ``vla_network/tools/out``.
"""
