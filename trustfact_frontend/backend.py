import json
import math
import http.client
import ipaddress
import re
import socket
import ssl
import time
from urllib.parse import urlsplit, urljoin, urlunsplit, unquote
import torch

from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DEPLOYMENT = (
    ROOT / "TrustFact_Model" / "TrustFact_Model"
)

MODEL_PATH = DEPLOYMENT / "model"

CONFIG_PATH = DEPLOYMENT / "final_model_config.json"

FRONTEND_PATH = (
    Path(__file__).resolve().parent
    / "trustfact_frontend"
    / "TrustFact_Frontend.html"
)

# --------------------------------------------------
# 2. Load frozen model configuration
# --------------------------------------------------

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = json.load(f)

LABELS = config["labels"]
TEMPERATURE = config["temperature"]
THRESHOLD = config["confidence_threshold"]
MAX_LENGTH = config["max_length"]

DEVICE = torch.device("cpu")

# --------------------------------------------------
# 3. Load trained model
# --------------------------------------------------

print("Loading TrustFact model...")

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)

model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)

model.to(DEVICE)
model.eval()

assert model.config.num_labels == len(LABELS)
assert [
    model.config.id2label[i]
    for i in range(len(LABELS))
] == LABELS

assert TEMPERATURE > 0
assert 0 <= THRESHOLD <= 1

print("TrustFact model loaded successfully.")
print("Temperature:", TEMPERATURE)
print("Confidence threshold:", THRESHOLD)

# --------------------------------------------------
# 4. Initialize FastAPI
# --------------------------------------------------

app = FastAPI(
    title="TrustFact API",
    description="Experimental calibrated misinformation classifier",
    version="1.1.0"
)

class CheckRequest(BaseModel):
    text: str | None = None
    url: str | None = None

# --------------------------------------------------
# 5. Prediction function
# --------------------------------------------------

def predict_claim(claim):

    token_count = len(tokenizer(claim, truncation=False)["input_ids"])

    inputs = tokenizer(
        claim,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH
    ).to(DEVICE)

    with torch.inference_mode():

        logits = model(**inputs).logits

        probabilities = torch.softmax(
            logits / TEMPERATURE,
            dim=1
        )[0]

    probabilities = probabilities.cpu().tolist()

    predicted_id = max(
        range(len(probabilities)),
        key=lambda i: probabilities[i]
    )

    predicted_label = LABELS[predicted_id]

    confidence = probabilities[predicted_id]

    sorted_probs = sorted(
        probabilities,
        reverse=True
    )

    margin = sorted_probs[0] - sorted_probs[1]

    entropy = -sum(
        p * math.log(max(p, 1e-12))
        for p in probabilities
    ) / math.log(len(LABELS))

    accepted = confidence >= THRESHOLD

    return {
        "claim": claim,
        "token_count": token_count,
        "max_length": MAX_LENGTH,
        "truncated": token_count > MAX_LENGTH,
        "model_name": config["model"],
        "predicted_label": predicted_label,
        "calibrated_confidence": confidence,
        "confidence_threshold": THRESHOLD,
        "temperature": TEMPERATURE,
        "accepted": accepted,

        "decision": (
            predicted_label
            if accepted
            else "Insufficient confidence"
        ),

        "probabilities": {
            label: probability
            for label, probability
            in zip(LABELS, probabilities)
        },

        "uncertainty": {
            "normalized_entropy": entropy,
            "prediction_margin": margin,
            "uncertainty_score": 1 - confidence
        },

        "evidence_verified": False,

        "warning": (
            "Experimental model prediction. "
            "No independent factual evidence was retrieved."
        )
    }

# --------------------------------------------------
# 6. API endpoints
# --------------------------------------------------

@app.get("/")
def home():
    return FileResponse(FRONTEND_PATH)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": config["model"],
        "device": str(DEVICE),
        "temperature": TEMPERATURE,
        "confidence_threshold": THRESHOLD,
        "model_loaded": True,
        "url_analysis": True
    }


# URL retrieval: connect only to a validated public IP, preserving TLS hostname.
# No proxy, cookies, credentials, automatic redirects or secondary downloads.
MAX_PAGE_BYTES = 2_000_000
MAX_URL_CLAIMS = 8


def public_destination(url):
    try:
        if len(url) > 2048 or any(ord(c) <= 32 or ord(c) == 127 for c in url) or "\\" in url:
            raise ValueError()
        u = urlsplit(url)
        if u.scheme not in ("http", "https") or not u.hostname or u.username is not None or u.password is not None:
            raise ValueError()
        port = 443 if u.scheme == "https" else 80
        if u.port not in (None, port):
            raise ValueError()
        host = u.hostname.encode("idna").decode("ascii")
        addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        if not addresses:
            raise ValueError()
        for family, _, _, _, address in addresses:
            ip = ipaddress.ip_address(address[0])
            if not ip.is_global or ip.is_multicast or ip.is_reserved or getattr(ip, "ipv4_mapped", None) is not None:
                raise ValueError()
        return u, host, port, addresses[0][4][0]
    except (ValueError, OSError, UnicodeError):
        raise HTTPException(400, "Enter a valid public HTTP or HTTPS article URL. Private networks and custom ports are blocked.")


class PinnedHTTP(http.client.HTTPConnection):
    def __init__(self, host, port, ip, secure, timeout):
        super().__init__(host, port, timeout=timeout)
        self.ip, self.secure = ip, secure

    def connect(self):
        sock = socket.create_connection((self.ip, self.port), self.timeout)
        try:
            self.sock = ssl.create_default_context().wrap_socket(sock, server_hostname=self.host) if self.secure else sock
        except Exception:
            sock.close()
            raise


def fetch_article_html(url):
    deadline = time.monotonic() + 25
    for _ in range(5):
        u, host, port, ip = public_destination(url)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise HTTPException(504, "Article retrieval timed out.")
        conn = PinnedHTTP(host, port, ip, u.scheme == "https", min(8, remaining))
        try:
            target = urlunsplit(("", "", u.path or "/", u.query, ""))
            conn.request("GET", target, headers={"User-Agent": "TrustFactResearch/1.1", "Accept": "text/html,application/xhtml+xml", "Accept-Encoding": "identity", "Connection": "close"})
            response = conn.getresponse()
            if response.status in (301, 302, 303, 307, 308):
                location = response.getheader("Location")
                if not location:
                    raise HTTPException(422, "Invalid article redirect.")
                url = urljoin(url, location)
                continue
            if response.status != 200:
                raise HTTPException(422, f"Website returned HTTP {response.status}. Try a public article or paste its text.")
            content_type = response.getheader("Content-Type", "").split(";")[0].strip().lower()
            if content_type not in ("text/html", "application/xhtml+xml") or response.getheader("Content-Encoding", "identity").lower() != "identity":
                raise HTTPException(422, "Only uncompressed HTML article pages are supported.")
            body = bytearray()
            while True:
                if time.monotonic() > deadline:
                    raise HTTPException(504, "Article retrieval timed out.")
                chunk = response.read1(65536)
                if not chunk:
                    break
                body.extend(chunk)
                if len(body) > MAX_PAGE_BYTES:
                    raise HTTPException(413, "Webpage exceeds the 2 MB limit.")
            return bytes(body), url
        except (OSError, http.client.HTTPException, UnicodeError):
            raise HTTPException(502, "Could not retrieve the article. It may be blocked or unavailable.")
        finally:
            conn.close()
    raise HTTPException(422, "Too many article redirects.")


def article_title(doc, html, final_url):
    from lxml import html as lxml_html
    candidates = [doc.get("title")]
    try:
        tree = lxml_html.fromstring(html)
        candidates.extend(tree.xpath('//meta[@property="og:title"]/@content | //meta[@name="twitter:title"]/@content'))
        candidates.extend(tree.xpath('//main//h1//text() | //article//h1//text()'))
        candidates.extend(tree.xpath('//title/text()'))
        candidates.extend(tree.xpath('//h1//text()'))
    except Exception:
        pass
    for title in candidates:
        if isinstance(title, str):
            title = " ".join(title.split())
            if title and title.lower() not in {"untitled", "untitled article", "none"}:
                return title[:300]
    parts = urlsplit(final_url)
    slug = unquote(parts.path.rstrip("/").rsplit("/", 1)[-1])
    return (slug.replace("-", " ").replace("_", " ") or parts.hostname or "Public webpage")[:300] + " (URL fallback)"


def analyze_url(url):
    try:
        import trafilatura
    except ImportError:
        raise HTTPException(503, "Install trafilatura to enable article extraction.")
    html, final_url = fetch_article_html(url)
    try:
        doc = trafilatura.bare_extraction(html, url=final_url, include_comments=False, include_tables=False, favor_precision=True, as_dict=True)
    except Exception:
        raise HTTPException(422, "Article extraction failed. Try another URL or paste the claim.")
    if not doc or not doc.get("text"):
        raise HTTPException(422, "No readable article text found. Paywalls and JavaScript-only pages are not supported.")
    text = doc["text"]
    if len(text.split()) < 30:
        raise HTTPException(422, "Too little readable article text. Try a full article.")
    candidates = []
    skipped_over_limit = 0
    seen = set()
    for paragraph in text.splitlines():
        for sentence in re.split(r'(?<=[.!?])\s+', paragraph):
            sentence = " ".join(sentence.split())
            if not (8 <= len(sentence.split()) and len(sentence) <= 1000) or sentence.endswith("?") or sentence in seen:
                continue
            if len(tokenizer(sentence, truncation=False)["input_ids"]) > MAX_LENGTH:
                skipped_over_limit += 1
                continue
            seen.add(sentence)
            candidates.append(sentence)
            if len(candidates) >= MAX_URL_CLAIMS:
                break
        if len(candidates) >= MAX_URL_CLAIMS:
            break
    if not candidates:
        raise HTTPException(422, "No suitable sentence-length inputs found. Paste a specific claim instead.")
    results = [predict_claim(sentence) for sentence in candidates]
    return {"kind": "article", "source_url": final_url, "title": article_title(doc, html, final_url), "article_word_count": len(text.split()), "analyzed_count": len(results), "accepted_count": sum(r["accepted"] for r in results), "abstained_count": sum(not r["accepted"] for r in results), "skipped_over_limit": skipped_over_limit, "results": results, "evidence_verified": False, "warning": "First eligible sentences only, selected heuristically. Not an article verdict or independent fact check. English claim model; article performance and calibration are unvalidated."}


@app.post("/check")
def check_claim(request: CheckRequest):
    claim = (request.text or "").strip()
    url = (request.url or "").strip()
    if claim and url:
        raise HTTPException(400, "Submit either a statement or an article URL, not both.")
    if url:
        return analyze_url(url)
    if not claim:
        raise HTTPException(400, "Please enter a statement.")
    if re.fullmatch(r"(?i)(?:https?://|www\.)\S+", claim):
        raise HTTPException(400, "Use URL mode to analyze a webpage, or paste the claim text.")
    if len(claim) > 5000:
        raise HTTPException(400, "Statement is too long.")
    return predict_claim(claim)

# --------------------------------------------------
# 7. Live SHAP and LIME explainability
# --------------------------------------------------

import numpy as np
import threading

EXPLANATION_LOCK = threading.Lock()


def predict_calibrated_batch(texts):

    texts = [str(text) for text in texts]

    results = []

    for start in range(0, len(texts), 16):

        batch = texts[start:start + 16]

        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        ).to(DEVICE)

        with torch.inference_mode():

            logits = model(**inputs).logits

            probabilities = torch.softmax(
                logits / TEMPERATURE,
                dim=1
            )

        results.append(
            probabilities.cpu().numpy()
        )

    return np.concatenate(results, axis=0)


class ExplainRequest(BaseModel):
    text: str
    method: str = "lime"


@app.post("/explain")
def explain_claim(request: ExplainRequest):

    claim = request.text.strip()
    method = request.method.lower().strip()

    if not claim:
        raise HTTPException(
            status_code=400,
            detail="Please enter a statement."
        )

    if method not in ["shap", "lime"]:
        raise HTTPException(
            status_code=400,
            detail="Method must be shap or lime."
        )

    token_count = len(
        tokenizer(claim)["input_ids"]
    )

    if token_count > MAX_LENGTH:
        raise HTTPException(
            status_code=400,
            detail="Statement exceeds explanation token limit."
        )

    if not EXPLANATION_LOCK.acquire(blocking=False):
        raise HTTPException(
            status_code=429,
            detail="Another explanation is running."
        )

    try:

        prediction = predict_claim(claim)

        predicted_label = prediction["predicted_label"]

        predicted_id = LABELS.index(predicted_label)

        features = []

        # ----------------------------
        # LIME explanation
        # ----------------------------

        if method == "lime":

            from lime.lime_text import LimeTextExplainer

            explainer = LimeTextExplainer(
                class_names=LABELS,
                random_state=42
            )

            explanation = explainer.explain_instance(
                claim,
                predict_calibrated_batch,
                labels=[predicted_id],
                num_features=10,
                num_samples=500
            )

            for word, weight in explanation.as_list(
                label=predicted_id
            ):

                features.append({
                    "token": word,
                    "weight": float(weight)
                })

        # ----------------------------
        # SHAP explanation
        # ----------------------------

        else:

            import shap

            masker = shap.maskers.Text(tokenizer)

            explainer = shap.Explainer(
                predict_calibrated_batch,
                masker,
                output_names=LABELS,
                algorithm="partition"
            )

            explanation = explainer(
                [claim],
                max_evals=500,
                batch_size=16
            )

            tokens = explanation.data[0]

            values = explanation.values[
                0, :, predicted_id
            ]

            for token, value in zip(tokens, values):

                token = str(token).strip()

                if token:

                    features.append({
                        "token": token,
                        "weight": float(value)
                    })

        features = sorted(
            features,
            key=lambda item: abs(item["weight"]),
            reverse=True
        )[:10]

        for feature in features:

            weight = feature["weight"]

            feature["direction"] = (
                "supports" if weight > 0
                else "opposes" if weight < 0
                else "neutral"
            )

        return {
            "claim": claim,
            "method": method.upper(),
            "predicted_label": predicted_label,
            "calibrated_confidence":
                prediction["calibrated_confidence"],
            "accepted": prediction["accepted"],
            "features": features,
            "warning": (
                "Explanations describe model behavior, "
                "not factual evidence."
            )
        }

    finally:

        EXPLANATION_LOCK.release()