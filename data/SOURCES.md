# Data sources

| File | Dataset | Original source | Rows x cols | SHA-256 |
|---|---|---|---|---|
| `raw/bank-additional-full.csv` | Bank Marketing (additional, full) | UCI ML Repository, id 222 — https://archive.ics.uci.edu/dataset/222/bank+marketing (file `bank-additional/bank-additional-full.csv`). Moro, S., Cortez, P., Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62, 22–31. | 41,188 x 21 | `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8` |
| `raw/housing.csv` | California Housing (1990 census, StatLib version with `ocean_proximity` and missing `total_bedrooms`) | Pace, R. K., Barry, R. (1997). Sparse spatial autoregressions. *Statistics & Probability Letters*, 33(3), 291–297. Copy distributed with Géron, *Hands-On Machine Learning* — https://github.com/ageron/handson-ml2/tree/master/datasets/housing | 20,640 x 10 | `8a3727f4cf54ac1a327f69b1d5b4db54c5834ea81c6e4efc0d163300022a685e` |

The working copy of the Bank Marketing file was obtained from a GitHub mirror
(https://raw.githubusercontent.com/selva86/datasets/master/bank-full.csv; despite the name it is the
`bank-additional-full` variant: 41,188 rows, `;`-separated, 4,640 "yes").
**TODO (Ufuk):** download the official UCI zip, and confirm the SHA-256 of `bank-additional-full.csv` matches the one above
(`shasum -a 256 bank-additional-full.csv` on macOS). If it does not match, replace the file and re-run everything.
