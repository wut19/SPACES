"""spaces.pipeline — end-to-end streaming orchestrator.

Runs the full DROID -> CEI -> masks -> inpainted -> extrinsic -> aligned ->
rendered -> composited pipeline as a **pipelined** DAG so multiple episodes are
processed concurrently at different stages, keeping the machine's GPU + CPU
busy end-to-end. See :mod:`spaces.pipeline.stream` for the entry point and the
resource notes.
"""
