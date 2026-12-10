# MTF Tool documentation

Project guides, calculation explanations and development references are stored
under `docs/`. The repository's root [README](../README.md) provides setup,
launch, test and build instructions.

## User guides

| Document | Contents |
| --- | --- |
| [MTF Tool user guide](guides/mtf_tool_user_guide.md) | Importing images and stacks, navigation, metadata and selected-slice exports. |
| [MTF user guide](guides/mtf_user_guide.md) | Mask setup, calculation, result views and exports. |
| [MTF fitting and measurement quality](guides/mtf_robust_calculation.md) | The active robust fit, quality criteria, Best Z eligibility and interpretation limits. |
| [Original worked MTF calculation](guides/mtf_calculation_explained.md) | Historical row-centroid engine: twelve calculation steps, formulas and measured examples. |
| [Original illustrated MTF calculation (Word)](guides/mtf_calculation_explained.docx) | The same historical calculation text with native equations and figures from recorded image data. |

The original Markdown and illustrated Word editions retain matching worked
examples from the row-centroid engine. Their fitting steps and numerical
results do not describe the revised algorithm. Maintain both editions together
when correcting those historical examples. The current calculation is described
separately in MTF fitting and measurement quality. The Word document embeds its
figures and can be read without separate image files.

## Development references

| Document | Contents |
| --- | --- |
| [SFRMAT5 reference baseline](development/sfrmat5_reference.md) | Pinned reference sources, synthetic fixtures, comparison results and replay commands. |
| [Separate SFRMAT5-derived engine](development/sfrmat5_candidate_engine.md) | The inactive candidate's calculation profile, deliberate differences and checks. |

The application uses `support/mtf.py`. The separate SFRMAT5-derived candidate
does not replace that calculator.

## Release documentation

The [portable-release README template](release/README.md) is copied by the
release builder to `README.md` at the package root. Its relative links target
that packaged location. The user guides retain their `docs/guides/` paths in
the release package.

Keep new project documentation in the appropriate `docs/` subdirectory and add
it to this index. Third-party documentation and licence notices remain beside
their source files so their provenance and pinned contents are preserved.
