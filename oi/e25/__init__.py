"""E25: FATURA2 release build (merged bf16 + GGUF Q8_0/Q4_K_M of the three adapters).

prereg/E25-fatura2-release-build.yaml holds the gates; the record formats (run IDs, gate-file paths) are fixed in spec
and score and pinned by tests/test_e25.py. Modules: spec (fixed facts), merge (S3), gguf (S5), infer (S4/S6 pre-checks and gated runs on a
host), score (laptop: manifests, gate verdicts, ledger text), dryrun_tiny (laptop dry-run on tiny models of real shapes).
"""
