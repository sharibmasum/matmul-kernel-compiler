# Golden-IR Test Fixtures

This directory holds expected deterministic IR dumps produced by `mkc::ir::dump_ir()` after each optimization pass in the `mkc` pipeline (`NFR-02`, `NFR-03`, `NFR-07`).

## Naming Convention
Files follow the numbered stage naming produced by `mkc::passes::PassManager`:

- `01_tiling.ir` — Output of `TilingPass` (`MKC-009`)
- `02_thread_mapping.ir` — Output of `ThreadMappingPass` (`MKC-010`)
- `03_smem_staging.ir` — Output of `SmemStagingPass` (`MKC-011`)
- `04_reg_blocking.ir` — Output of `RegBlockingPass` (`MKC-012`)
- `05_unrolling.ir` — Output of `UnrollingPass` (`MKC-013`)

## Usage in Tests
Unit tests use `mkc::test::expect_matches_golden_ir(actual_ir, "<filename>")` from `tests/test_utils.hpp`, which compares the exact IR string and prints a line-by-line diff on failure. All golden tests run CPU-only via `ctest` without requiring a GPU.
