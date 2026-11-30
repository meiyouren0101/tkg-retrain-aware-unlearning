# Third-party software

The public artifact includes RAU code and adapters. It does not redistribute the model implementations listed below.

| Component | Archived license checked | Distribution decision |
|---|---|---|
| TKBC, TNTComplEx and TComplEx | Creative Commons Attribution-NonCommercial 4.0 | Source excluded. Install the upstream Facebook Research TKBC project separately. The experiment used commit `8cf1934d3c0106bb698683d9094bcfad93bbfc56`. |
| TeAST | Apache License 2.0 | Source excluded to keep ownership boundaries explicit. The experiment used commit `d946ef1f0437f04b6dbc145291733cb63f169517`. |
| TeRo / ATISE codebase | MIT License, copyright Chengjin Xu | Source excluded. Install upstream separately. |
| RE-GCN | No license file was present in the archived experiment snapshot | Source excluded. Obtain it from the upstream authors and verify the current license before use. |
| SalUn reference implementation | MIT License, copyright OPTML Group | Source excluded. RAU contains only the integration layer. |
| SCRUB, SSD and Gradient Transformation | Implemented through research-specific adapters | Review and cite the original projects and papers before redistributing their source. No upstream source is bundled here. |
| IGPU | Earlier work by the same research group | The integration and proxy modules used by this paper are included under `baselines/igpu/`. |

Dataset licenses and access conditions remain those of the original ICEWS, YAGO and GDELT distributions. The Release attachment contains integer query identifiers and ranks. It does not contain raw event text.
