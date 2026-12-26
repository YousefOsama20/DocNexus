# DocNexus Phase 3 — Document classification

Run the PowerShell examples from the repository root. Use the existing DocNexus application settings.

## 3A · API and Phase 2 integration

```powershell
python -m pip install -r src/requirements.txt
python -m uvicorn main:app --app-dir src --host 127.0.0.1 --port 5050
```

Open [Swagger UI](http://127.0.0.1:5050/docs) or send this request from a second terminal.

```powershell
$api = "http://127.0.0.1:5050/api/v1/classification"
$body = @{document_id="demo"; text="Tax invoice`nInvoice number INV-204`nVAT 35"} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "$api/text" -Body $body -ContentType "application/json; charset=utf-8"
```

| POST endpoint | Input |
| --- | --- |
| `/api/v1/classification/text` | Inline text and optional document ID |
| `/api/v1/classification/file/{project_id}` | JSON with the `file_id` returned by the upload API |
| `/api/v1/classification/document` | The full Phase 2 preprocessing response or the `result.document` object from a completed job |

The [API](../../routes/classification.py) calls the [controller](../../controllers/ClassificationController.py) to preprocess text and uploads. The document endpoint reuses existing preprocessing results. The [schemas](../../models/schemas/Classification.py) preserve the order of loader records and their original page references.

## 3B · Bilingual rules

The default provider matches Arabic and English terms on a normalized copy of the text. [Rules](rules.yaml) assign 9 points for a heading, 2 for a mention, 3 per distinct field group and 5 for a pattern. Negative evidence deducts 6 points. A match needs at least 9 points and a 4-point lead over the runner-up. The API returns matching evidence and raw rule scores. Rule decisions have a null confidence value.

The invoice example returns `invoice_extractor`. Empty documents, conflicting headings, ambiguous matches, pro forma invoices, parsed attachment bundles and OCR review flags trigger `manual_review`.

## 3C · Prepare training data

```powershell
$env:PYTHONPATH="src"
python -m pip install -r src/requirements-classification.txt
python -m services.classification.training collect data/exports data/labels.jsonl
```

Put one Phase 2 export or completed job per JSON file in `data/exports`. Review the language and fill the label and template fields in the generated JSONL. Set supplier where available. You can also supply your own JSONL directly.

```json
{"document_id":"sample-1","language":"ar","template":"form-a","supplier":"vendor-7","text":"فاتورة ضريبية","label":"invoice"}
```

Use `ar`, `en` or `mixed` and a [supported label](../../models/enums/DocumentTypeEnum.py). Include unfamiliar document families labeled `unknown`. Use a common template ID for variants of the same layout.

```powershell
python -m services.classification.training prepare data/labels.jsonl data/v1
```

Use fresh output paths for each run. Preparation groups documents by supplier, template and text similarity, removes exact normalized duplicates and targets a 60/20/20 split. Each known class needs independent groups across all three splits. Validation and test also require unknown examples. The manifest records checksums for each split.

## 3D · Train traditional ML models

```powershell
python -m services.classification.training train data/v1 artifacts/classification/v1
```

Training compares word, character and combined TF-IDF features with logistic regression, linear SVM and multinomial Naive Bayes. Validation calibrates confidence, tunes rejection and selects the highest macro F1, using unknown recall to break ties. The output includes `validation.json` and `selected.joblib`.

For a local exercise, substitute `prepare demo data/v1` for the preparation arguments. The generated data uses shared vocabulary. The original demo used 108 training, 36 validation and 36 test examples. All nine models tied on validation. The rules and hybrid model classified all 36 synthetic test examples correctly. Production accuracy still requires evaluation on representative business documents.

## 3E · Optional Transformers

```powershell
python -m pip install -r src/requirements-transformer.txt
python -m services.classification.training transformer data/v1 artifacts/classification/bert-v1 mbert
python -m services.classification.training transformer data/v1 artifacts/classification/xlmr-v1 xlmr --epochs 3 --batch-size 4 --max-length 256
```

Named models download pretrained weights unless cached. A compatible local checkpoint path also works. The classifier averages logits across overlapping windows and saves the best validation epoch with tokenizer and calibration settings. Local smoke tests used small randomly initialized models. Pretrained accuracy remains unmeasured.

## 3F · Evaluate and enable models

```powershell
python -m services.classification.training evaluate data/v1 artifacts/classification/v1/test.json --ml artifacts/classification/v1/selected.joblib
```

Add `--transformer artifacts/classification/xlmr-v1` to compare a trained checkpoint. The report includes per-class and per-language metrics, confusion matrices, unknown recall, review rate, calibration error, latency and sampled process memory. Timings cover classification after text extraction.

Set the following process variables before starting the API. The [factory](ClassifierFactory.py) loads rules first, followed by optional ML and Transformer providers. Use only trusted local artifacts because joblib can execute code when loading models.

| Variable | Value |
| --- | --- |
| `DOCNEXUS_RULES` | Path to a custom rules YAML file |
| `DOCNEXUS_ML` | Absolute path to a validated `selected.joblib` |
| `DOCNEXUS_TRANSFORMER` | Absolute path to a fine-tuned checkpoint directory |

Run the focused tests after installing `src/requirements-test.txt` and any optional model dependencies.

```powershell
python -m pytest -q src/tests/classification src/tests/parsers/test_classification_api.py
```
