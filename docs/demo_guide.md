# Industrial Quality Inspector demo

Start the server with `bash scripts/run.sh -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false`. For SSH use a local port forward to port 8501. Point **MVTec AD directory** at the original dataset root. The fitted artifacts are included. Startup downloads the pretrained feature backbone if it is absent from the cache.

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
