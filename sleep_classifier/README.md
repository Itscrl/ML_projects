# Sleep classifier coursework

This revisits my final college sleep-classification assignment. The curated version uses the final notebook's nine numeric features for both training and inference. It preserves the literal `None` target, fits preprocessing on training rows, and exports the model, scaler and class labels as one checked bundle.

The original Flask app constructed 28 values, including invented gender/BMI defaults, despite the chosen final training variant using nine numeric inputs. That archived application and its saved artifacts remain outside this curated implementation. The new JSON app uses the shared contract and freshly trained artifacts.

## Train locally

Use Python 3.12 in a separate environment from the introductory notebooks:

```powershell
python -m venv .sleep-venv
.\.sleep-venv\Scripts\python.exe -m pip install -r sleep_classifier/requirements.lock
.\.sleep-venv\Scripts\python.exe -m sleep_classifier.train 'C:\Data\Sleep_health_and_lifestyle_dataset.csv' --output models/sleep
.\.sleep-venv\Scripts\python.exe -m sleep_classifier.app
```

Choose the actual CSV path. The example directory is not required or created by the code. Raw health records and trained model files are ignored by Git. A related sleep-health/lifestyle dataset is published on [Kaggle](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset); follow its source terms. The local coursework CSV used here has 404 rows and the checksum below, so do not assume another downloaded version is identical. Its full collection/extension provenance was not independently established in this cleanup.

The trainer rejects unknown labels and malformed/nonfinite features. Truly empty target cells are excluded and counted explicitly; the valid class named `None` is retained. Blood pressure splits into systolic/diastolic columns. A stratified 80/20 split with seed 42 happens before fitting MinMaxScaler or LabelEncoder. The dense network has 64 and 32 hidden units, dropout 0.3, and an output per observed training class. It trains for a fixed 60 epochs without using held-out rows to choose that budget.

Existing output directories are never overwritten. To retrain, choose a new directory and set `SLEEP_ARTIFACT_DIR` to it before starting the app. Relative artifact paths resolve from the repository root. `requirements.txt` lists direct dependencies; `requirements.lock` records the full environment used for this run. TensorFlow runs on CPU here; no GPU setup is required by these commands.

## API and artifacts

The app listens locally at `http://127.0.0.1:5001`. `GET /` lists the feature names, and `GET /status` describes the bundle actually loaded in that process. `POST /predict` accepts a JSON object with these feature names:

```json
{"Age":30,"Sleep Duration":7,"Quality of Sleep":7,"Physical Activity Level":60,"Stress Level":5,"Heart Rate":70,"Daily Steps":7000,"Systolic_BP":120,"Diastolic_BP":80}
```

Missing, negative or nonfinite numbers return 400. A valid request without a compatible loaded bundle returns 503. The numeric checks enforce a software contract, not clinically established input ranges. The response contains the predicted class and the model's uncalibrated class scores.

The bundle contains `model.keras`, `scaler.joblib`, `labels.joblib`, `manifest.json` and `evaluation.json`. The loader checks hashes, feature order and class dimensions before serving it. Hashes detect accidental mixing; they are not a trust signature. Only deserialize artifacts generated locally or obtained from a trusted source. Restart the server to load a replacement bundle.

## Recorded results, 1 December 2026

The local CSV contained 404 rows: 384 labeled examples and 20 empty targets. The retained targets were `None` (223), `Insomnia` (81) and `Sleep Apnea` (80). The split had 307 training and 77 held-out rows.

| Measure | Result |
| --- | ---: |
| Held-out accuracy | 0.935065 |
| Macro F1 | 0.909259 |
| Training-majority baseline accuracy | 0.584416 |

The full confusion matrix, source hash and per-class results are in [evaluation.json](evaluation.json). The source SHA-256 is `8a8f68ead5b1508f7061266e079991a2881ed4a1e379fb9fb993e587f044f42c`. TensorFlow 2.20.0 trained on CPU; a fresh bundle reload and real Flask-client prediction returned HTTP 200. Twelve unit tests passed, covering the contract, train-only scaling and API behavior.

The archived report's roughly 79% on 33 test rows is a different two-class run. Pandas' default NA parsing can discard the literal `None` labels; that result cannot be compared directly with this three-class split. The new score is still a small random-row academic evaluation. Similar/repeated participant profiles may cross a random split, and no independent patient cohort, calibration study or clinical validation was performed. It is an educational experiment, not a diagnostic service.

Run the checks with:

```powershell
.\.sleep-venv\Scripts\python.exe -m unittest discover -s tests -v
```
