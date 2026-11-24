"""Sauvegarde des réponses : un fichier JSON par personne, et un export CSV.

On a choisi le JSON pour stocker parce qu'il garde les listes et les
dictionnaires tels quels. Un fichier par réponse évite que deux personnes
écrivent dans le même fichier en même temps. L'export CSV (une ligne par
réponse) sert à analyser toutes les réponses dans un tableau (pandas, Excel).
"""

from __future__ import annotations

import csv
import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import RESPONSES_DIR
from .schemas import AnalysisResult, UserResponses

SCHEMA_VERSION = 1


def build_record(responses: UserResponses, result: AnalysisResult) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "submission_id": uuid.uuid4().hex,
        "submitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "responses": responses.to_dict(),
        "result": result.to_dict(),
    }


def save_submission(responses: UserResponses, result: AnalysisResult,
                    directory: Path = RESPONSES_DIR) -> Path:
    """Sauvegarde les réponses et les résultats, et renvoie le chemin du fichier."""
    directory.mkdir(parents=True, exist_ok=True)
    record = build_record(responses, result)
    stamp = record["submitted_at"].replace(":", "").replace("-", "")[:15]
    path = directory / f"{stamp}_{record['submission_id'][:8]}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_submissions(directory: Path = RESPONSES_DIR) -> list[dict[str, Any]]:
    """Relit toutes les réponses sauvegardées (par exemple pour les analyser dans le notebook)."""
    if not directory.exists():
        return []
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(directory.glob("*.json"))]


def flatten_record(record: dict[str, Any]) -> dict[str, Any]:
    """Aplatit une soumission en une ligne de tableau (réponses + principaux résultats)."""
    resp, res = record["responses"], record["result"]
    row: dict[str, Any] = {
        "submission_id": record.get("submission_id"),
        "submitted_at": record.get("submitted_at"),
        "respondent": resp.get("respondent"),
        "education": resp.get("education"),
        "experience": resp.get("experience"),
        "interest_blocks": ";".join(resp.get("interest_blocks", [])),
        "tools": ";".join(resp.get("tools", [])),
        "guided_yes": ";".join(q for q, v in resp.get("guided", {}).items() if v),
    }
    row.update({f"likert_{b}": v for b, v in sorted(resp.get("likert", {}).items())})
    row.update({f"text_{q}": t for q, t in resp.get("open_answers", {}).items()})
    row["n_evidence"] = len(res.get("evidence", []))
    row["n_discarded"] = len(res.get("discarded", []))
    row["global_coverage"] = res.get("global_coverage")
    row.update({f"coverage_{b}": v for b, v in res.get("block_coverage", {}).items()})
    for rank, rec in enumerate(res.get("top_recommendations", []), start=1):
        row[f"top{rank}_job"] = rec["title"]
        row[f"top{rank}_score"] = round(rec["score"], 4)
    return row


def records_to_csv(records: list[dict[str, Any]]) -> str:
    """Convertit des soumissions en texte CSV (colonnes = union des clés, ordre stable)."""
    rows = [flatten_record(r) for r in records]
    columns: list[str] = list(dict.fromkeys(k for row in rows for k in row))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def export_csv(directory: Path = RESPONSES_DIR, output: Path | None = None) -> Path:
    """Écrit `submissions.csv` (toutes les soumissions JSON du dossier, une ligne chacune)."""
    output = output or directory / "submissions.csv"
    output.write_text(records_to_csv(load_submissions(directory)), encoding="utf-8")
    return output

