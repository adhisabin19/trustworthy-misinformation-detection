## Week 6 — Trustworthy Classification and Application Deployment

TrustFact is an experimental six-class misinformation classification system developed as part of the CPSC 59000 capstone project at Lewis University.

### Research Results

| Metric | Result |
|---|---:|
| Selected model | DistilBERT V1 |
| Validation Macro-F1 | 0.2742 |
| Test accuracy | 29.04% |
| Test Macro-F1 | 0.2777 |
| Validation ECE reduction | 70.61% |
| Test ECE reduction | 84.78% |
| Temperature | 1.429502 |
| Confidence threshold | 0.275 |
| Selective accuracy | 31.09% |
| Test coverage | 59.91% |

### Application Features

- Six-class LIAR statement classification
- Temperature-scaled confidence calibration
- Uncertainty estimation and prediction abstention
- Live SHAP and LIME explanations
- FastAPI REST backend
- Interactive HTML, CSS and JavaScript frontend
- Browser-based prediction history
- Light and dark themes

### Running the Application Locally

Create and activate a Python virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the deployment dependencies:

```powershell
python -m pip install -r requirements-deployment.txt
```

Obtain the trained TrustFact deployment package separately and extract it into the project root. The backend expects the following paths:

```text
TrustFact_Model/
    TrustFact_Model/
        model/
        final_model_config.json
```

Verify local model inference:

```powershell
python test_local_model.py
```

Start the application:

```powershell
python -m uvicorn backend:app --app-dir trustfact_frontend --host 127.0.0.1 --port 8000
```

Frontend: http://127.0.0.1:8000/

API documentation: http://127.0.0.1:8000/docs

### Research Limitations

TrustFact is a research prototype, not an independent fact-checking service. The model uses statement text alone and does not retrieve external factual evidence. Calibration improves confidence reliability but does not improve classification accuracy. Model explanations describe predictive behavior rather than factual correctness.

### Authors

- Sabin Adhikari
- Mohammad Hasan Ali Alshaggah

Lewis University — Fall 2026
## Final Research Evaluation (Week 7)

TrustFact uses a frozen DistilBERT V1 model for experimental
six-class misinformation classification.

### Final Held-Out Test Results

| Metric | Result |
|---|---:|
| Test samples | 1,267 |
| Accuracy | 29.04% |
| Macro-F1 | 0.2777 |
| Expected Calibration Error (Before) | 0.0559 |
| Expected Calibration Error (After) | 0.0085 |
| ECE Reduction | 84.78% |
| Selective Accuracy | 31.09% |
| Coverage | 59.91% |

### Matched LLM Benchmark

All three models were evaluated on the same 300 balanced
LIAR validation statements.

| Metric | TrustFact | ChatGPT | Claude |
|---|---:|---:|---:|
| Accuracy | 28.67% | 31.33% | 27.00% |
| Macro-F1 | 0.2830 | 0.3192 | 0.2610 |
| Mean Ordinal Error | 1.2600 | 1.0533 | 1.2667 |
| Within One Step | 66.00% | 75.00% | 61.33% |
| Quadratic Weighted Kappa | 0.4517 | 0.6076 | 0.4598 |

Paired bootstrap analysis used 2,000 resamples and 95%
confidence intervals. No pairwise accuracy or Macro-F1
difference was statistically conclusive.

### Final Model Configuration

- Model: DistilBERT V1
- Temperature: 1.429501592373375
- Confidence threshold: 0.275
- Maximum input length: 128 tokens
- Explainability: SHAP and LIME

### Final Portal Features

- Text-based six-class classification
- Public webpage URL analysis
- Article title and main-text extraction
- Analysis of up to eight eligible article sentences
- Calibrated class probabilities
- Confidence-based abstention
- Token truncation detection
- Interactive SHAP and LIME explanations
- Browser-local prediction history
- JSON prediction report export
- Light and dark themes
- Invalid input and restricted URL handling

### Launch the Portal

Install the deployment dependencies:

```powershell
python -m pip install -r requirements-deployment.txt
```

From the repository root, with the trained model installed
in its configured local directory, execute:

```powershell
python -m uvicorn backend:app --app-dir trustfact_frontend --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ in your browser.

### Week 7 Research Artifacts

- Final evaluation notebook: notebooks/
- Research figures: reports/week7/figures/
- LLM comparison metrics: reports/week7/llm_benchmark/
- Subgroup evaluation: reports/week7/robustness/
- Master summary: reports/week7/week7_master_summary.json
- Reproducibility metadata: reports/week7/reproducibility_environment.json

### Research Limitations

- Low exact-class classification accuracy.
- No independent external factual evidence verification.
- URL analysis is sentence classification, not article fact-checking.
- Article-domain accuracy and calibration remain unvalidated.
- Potential LLM pretraining contamination.
- Matched LLM benchmark uses validation data.
- Bootstrap intervals are unadjusted for multiple comparisons.
- Subgroup analyses are exploratory.
- Independent cross-domain evaluation remains future work.

