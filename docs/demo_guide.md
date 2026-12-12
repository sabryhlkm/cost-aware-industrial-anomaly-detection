# Industrial Quality Inspector demo

From the repository root, run `python3 group16_program.py` on Linux or `py group16_program.py` on Windows. Place MVTec AD categories in `Dataset/` and select one in the sidebar. For SSH access, forward port 8501 to localhost. The fitted artifacts are included, and the first inspection downloads the pretrained backbone if it is absent from the cache.

| Time | Demonstration |
|---|---|
| 0–45 s | Select Bottle and a held-out good image. Run live inference and compare the map, raw score and decision threshold. |
| 45–90 s | Run one Bottle defect. Compare the localized evidence and inspect the acceptance decision. Use the F1 and cost threshold toggle. |
| 90–120 s | In Decision economics, adjust defect prevalence or escape cost. Show the validation cost curves and the resulting held-out projections. |
| 120–150 s | In Simulated SPC, select abrupt change and explain chart limits, alarm batches, and the need for an operator investigation. |

Exact held-out identifiers and their economic decisions are available in the sample table below and in the prediction files. The demo screenshots are maintained with the private academic evidence.

| Sample | Template | PatchCore |
|---|---|---|
| `bottle/test/good/000.png` | Accept | Accept |
| `bottle/test/broken_large/000.png` | Reject | Reject |
| `bottle/test/contamination/003.png` | Reject | Accept |
