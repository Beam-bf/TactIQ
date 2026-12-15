# TactiQ AI · Football passing analysis

[Open the dashboard](https://tact-iq-omega.vercel.app/) · [Model evaluation](frontend/public/model-evaluation.json) · [Expected threat validation](frontend/public/xt-validation.json)

Which passing routes gain territory, and which ones frequently break down? TactiQ uses React and TypeScript to explore pass locations, completion risk and expected threat (xT). The Python analysis exports model parameters and evaluation results for the browser.

![TactiQ showing the match explorer and passing analysis](docs/dashboard.jpg)

## Explore a match

1. Start with Brazil vs Belgium. Choose a team and filter by player to see how the passing map changes.
2. Compare routes in the scouting report. Look at both pass volume and threat gained.
3. Open **Model Report** to compare the classifier against the baseline.

The [bundled data](frontend/public/matches.json) contains 3,005 passes across three 2018 World Cup matches. The app selects the first StatsBomb match after loading the file. Synthetic examples are available as a fallback.

## What the model measures

The [logistic regression](analytics/train_pass_model.py) uses the starting coordinates, horizontal and vertical displacement, pass distance and minute. Because the recorded endpoint is a feature, this is a retrospective analysis. It cannot predict the outcome before a player decides where to pass.

The saved evaluation covers **12,879 passes in 13 held-out matches**. At the selected 0.80 completion threshold, the model identified 71.4% of incomplete passes, with 38.0% precision. Its overall accuracy of 70.8% is below the 79.9% baseline that calls every pass complete. That baseline catches no incomplete passes. The model's ROC AUC was 0.785.

The [xT grid](frontend/src/xt-grid.json) is separate from the pass classifier. [Validation](analytics/validate_xt.py) compares positive xT gains with shots in the same possession. Across 8,760 possessions the saved shot discrimination AUC was 0.758. This association does not establish causation.

## Run locally

```sh
cd frontend
npm ci
npm run dev
```

Open the URL printed by Vite. Run `npm run build` in the same directory to type-check and build the dashboard. The bundled exports let you explore it without running Python.

## Data and reproducibility

[StatsBomb Open Data](https://github.com/statsbomb/open-data) provides the match events. Review its terms and attribution requirements before republishing analyses. The [importer](analytics/import_statsbomb.py), [Python dependencies](analytics/requirements-ml.txt) and [model export](frontend/public/pass-model.json) show how the data reaches the UI. Running the scripts can replace the bundled exports.
