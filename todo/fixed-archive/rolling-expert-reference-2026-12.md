### [FIXED] Training releases omitted the 2022–2024 expert references

- **Cause.** At `2788a3d1`, `src/data/release.py` and the standalone
  `src/scripts/build_evaluation_reference.py` used only the final test year.
  A release with 7,178 rows for 2025 could pass even though three rolling
  origins lacked the secondary `weekly_reference_top24` cohort.
- **Fix.** Fetch each rolling origin separately. Reuse the preflight in
  `src/shared/evaluation_cohorts.py` before replacing the archive. Check the
  full merged slate before uploading a selectively refreshed file.
- **Evidence.** A local production build added 20,786 archived rows. Every
  2025 key, score and rank matched the previous release. Of 432 position-weeks,
  413 had complete top 24s. [ADR-0024](../../docs/adr/0024-fair-comparison-and-evaluation-cohorts.md)
  documents why 2022 K and 2023 Week 1 K remain unavailable.
- **Lesson.** Check every required week and rank on the same recipe used
  for evaluation. A position appearing once in a file cannot establish coverage.
