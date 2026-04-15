from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import requests

from alpha_engine.env_loader import load_local_env
from alpha_engine.utils import AlphaCandidate, EngineConfig

load_local_env()


API_BASE = "https://api.worldquantbrain.com"
PLATFORM_BASE = "https://platform.worldquantbrain.com"


class WQBrainSubmissionError(RuntimeError):
    pass


class WQBrainBiometricRequired(WQBrainSubmissionError):
    pass


@dataclass(slots=True)
class RemoteSubmissionResult:
    attempted: bool
    status: str
    submitted: bool = False
    simulation_url: str | None = None
    remote_alpha_id: str | None = None
    remote_alpha_url: str | None = None
    remote_sharpe: float | None = None
    remote_fitness: float | None = None
    remote_turnover: float | None = None
    remote_sub_universe_sharpe: float | None = None
    remote_checks: list[dict[str, Any]] | None = None
    submit_checks: list[dict[str, Any]] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RemoteSubmissionResult":
        return cls(
            attempted=bool(payload.get("attempted", False)),
            status=str(payload.get("status", "")),
            submitted=bool(payload.get("submitted", False)),
            simulation_url=payload.get("simulation_url"),
            remote_alpha_id=payload.get("remote_alpha_id"),
            remote_alpha_url=payload.get("remote_alpha_url"),
            remote_sharpe=_coerce_float(payload.get("remote_sharpe")),
            remote_fitness=_coerce_float(payload.get("remote_fitness")),
            remote_turnover=_coerce_float(payload.get("remote_turnover")),
            remote_sub_universe_sharpe=_coerce_float(payload.get("remote_sub_universe_sharpe")),
            remote_checks=payload.get("remote_checks") if isinstance(payload.get("remote_checks"), list) else None,
            submit_checks=payload.get("submit_checks") if isinstance(payload.get("submit_checks"), list) else None,
            error=str(payload.get("error")) if payload.get("error") is not None else None,
        )

    def primary_failure_reason(self) -> str | None:
        if self.submitted:
            return None
        if self.status == "already_submitted":
            return None
        failed_check = self._first_failed_check(self.submit_checks) or self._first_failed_check(self.remote_checks)
        if failed_check:
            return f"remote_{failed_check}"
        if self.remote_turnover is not None and self.remote_turnover > 0.70:
            return "remote_turnover_high"
        if self.remote_sub_universe_sharpe is not None and self.remote_sub_universe_sharpe < 0.48:
            return "remote_low_sub_universe_sharpe"
        if self.status:
            return f"remote_{self.status}"
        return "remote_failed"

    def remote_quality_score(self, local_fitness: float | None = None, local_sharpe: float | None = None) -> float:
        if self.status in {"missing_credentials", "network_error", "biometric_required", "disabled", "skipped_local_gate"}:
            return 0.0
        if self.status == "already_submitted":
            return 0.25

        reward = 1.8 if self.submitted else -1.8
        if self.remote_fitness is not None:
            reward += 0.55 * float(self.remote_fitness)
        elif local_fitness is not None:
            reward += 0.10 * float(local_fitness)
        if self.remote_sharpe is not None:
            reward += 0.35 * float(self.remote_sharpe)
        elif local_sharpe is not None:
            reward += 0.10 * float(local_sharpe)
        if self.remote_sub_universe_sharpe is not None:
            reward += 0.25 * float(self.remote_sub_universe_sharpe)
        if self.remote_turnover is not None:
            if 0.01 <= float(self.remote_turnover) <= 0.70:
                reward += 0.15
            else:
                reward -= min(1.0, abs(float(self.remote_turnover) - 0.70) * 2.0)
        if self.primary_failure_reason() is not None:
            reward -= 0.45
        return float(max(-3.0, min(3.0, reward)))

    @staticmethod
    def _first_failed_check(checks: list[dict[str, Any]] | None) -> str | None:
        if not checks:
            return None
        for check in checks:
            if not isinstance(check, dict):
                continue
            result = str(check.get("result", "")).strip().upper()
            if result in {"FAIL", "ERROR"}:
                name = str(check.get("name", "")).strip().lower()
                return name or "check_failed"
        return None


class WorldQuantBrainSubmitter:
    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.credentials_path = Path(config.brain_credentials_path).resolve()
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "alpha-engine/1.0"})
        self._logged_in = False
        self._email: str | None = None
        self._password: str | None = None

    @property
    def is_enabled(self) -> bool:
        return bool(self.config.brain_submit_enabled)

    def is_configured(self) -> bool:
        email, password = self._load_credentials()
        return bool(email and password)

    def submit_candidate(self, candidate: AlphaCandidate) -> RemoteSubmissionResult:
        if candidate.metrics is None or not candidate.metrics.brain_passed:
            return RemoteSubmissionResult(attempted=False, status="skipped_local_gate")
        if not self.is_enabled:
            return RemoteSubmissionResult(attempted=False, status="disabled")

        try:
            if not self.is_configured():
                return RemoteSubmissionResult(
                    attempted=False,
                    status="missing_credentials",
                    error=(
                        f"Missing WorldQuant BRAIN credentials. Provide {self.credentials_path} "
                        "or set WQ_BRAIN_EMAIL and WQ_BRAIN_PASSWORD."
                    ),
                )
            self._ensure_login()
            simulation_url = self._start_simulation(candidate.expression)
            alpha_id = self._poll_simulation(simulation_url)
            alpha_payload = self._get_alpha(alpha_id)
            remote_metrics = alpha_payload.get("is", {}) if isinstance(alpha_payload, dict) else {}
            submit_response = self._submit_alpha(alpha_id)
            return RemoteSubmissionResult(
                attempted=True,
                status="submitted" if submit_response["submitted"] else submit_response["status"],
                submitted=bool(submit_response["submitted"]),
                simulation_url=simulation_url,
                remote_alpha_id=alpha_id,
                remote_alpha_url=f"{PLATFORM_BASE}/alpha/{alpha_id}",
                remote_sharpe=_coerce_float(remote_metrics.get("sharpe")),
                remote_fitness=_coerce_float(remote_metrics.get("fitness")),
                remote_turnover=_coerce_float(remote_metrics.get("turnover")),
                remote_sub_universe_sharpe=self._extract_sub_universe_value(remote_metrics.get("checks")),
                remote_checks=self._normalize_checks(remote_metrics.get("checks")),
                submit_checks=self._normalize_checks(submit_response.get("checks")),
            )
        except WQBrainBiometricRequired as exc:
            return RemoteSubmissionResult(attempted=True, status="biometric_required", error=str(exc))
        except WQBrainSubmissionError as exc:
            return RemoteSubmissionResult(attempted=True, status="submission_error", error=str(exc))
        except requests.RequestException as exc:
            return RemoteSubmissionResult(attempted=True, status="network_error", error=str(exc))

    def _load_credentials(self) -> tuple[str | None, str | None]:
        if self._email and self._password:
            return self._email, self._password

        email = os.getenv("WQ_BRAIN_EMAIL")
        password = os.getenv("WQ_BRAIN_PASSWORD")
        if email and password:
            self._email, self._password = email, password
            return self._email, self._password

        if self.credentials_path.exists():
            try:
                payload = json.loads(self.credentials_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise WQBrainSubmissionError(f"Invalid JSON in {self.credentials_path}: {exc}") from exc
            email = str(payload.get("email", "")).strip()
            password = str(payload.get("password", "")).strip()
            if email and password:
                self._email, self._password = email, password
        return self._email, self._password

    def _ensure_login(self) -> None:
        if self._logged_in:
            return
        email, password = self._load_credentials()
        if not email or not password:
            raise WQBrainSubmissionError("WorldQuant BRAIN credentials are not configured.")

        self.session.auth = (email, password)
        response = self.session.post(
            f"{API_BASE}/authentication",
            timeout=self.config.request_timeout,
        )
        payload = self._safe_json(response)
        if "user" not in payload:
            inquiry = payload.get("inquiry")
            if inquiry:
                persona_url = f"{API_BASE}/authentication/persona?inquiry={inquiry}"
                raise WQBrainBiometricRequired(
                    "WorldQuant BRAIN requires biometric authentication before automation can continue. "
                    f"Complete it here, then rerun: {persona_url}"
                )
            raise WQBrainSubmissionError(f"Authentication failed: {payload}")
        self._logged_in = True

    def _request(self, method: str, url: str, **kwargs):
        response = self.session.request(method, url, timeout=self.config.request_timeout, **kwargs)
        if response.status_code == 401:
            self._logged_in = False
            self._ensure_login()
            response = self.session.request(method, url, timeout=self.config.request_timeout, **kwargs)
        return response

    def _simulation_payload(self, expression: str) -> dict[str, Any]:
        return {
            "regular": expression,
            "type": "REGULAR",
            "settings": {
                "nanHandling": self.config.brain_submit_nan_handling,
                "instrumentType": "EQUITY",
                "delay": int(self.config.brain_delay),
                "universe": self.config.brain_submit_universe,
                "truncation": float(self.config.brain_truncation),
                "unitHandling": "VERIFY",
                "pasteurization": self.config.brain_submit_pasteurization,
                "region": self.config.brain_submit_region,
                "language": "FASTEXPR",
                "decay": int(self.config.brain_decay),
                "neutralization": str(self.config.brain_neutralization).upper(),
                "visualization": False,
            },
        }

    def _start_simulation(self, expression: str) -> str:
        response = self._request(
            "POST",
            f"{API_BASE}/simulations",
            json=self._simulation_payload(expression),
        )
        if response.status_code >= 400:
            raise WQBrainSubmissionError(f"Simulation start failed: {response.status_code} {response.text[:300]}")
        location = response.headers.get("Location")
        if not location:
            raise WQBrainSubmissionError("WorldQuant BRAIN did not return a simulation location.")
        return urljoin(API_BASE, location)

    def _poll_simulation(self, simulation_url: str) -> str:
        deadline = time.time() + max(60, int(self.config.brain_submit_timeout_seconds))
        while time.time() < deadline:
            response = self._request("GET", simulation_url)
            payload = self._safe_json(response)
            alpha_id = payload.get("alpha")
            if alpha_id:
                return str(alpha_id)
            if response.status_code >= 400:
                raise WQBrainSubmissionError(f"Simulation polling failed: {response.status_code} {payload}")
            message = str(payload.get("message", "")).strip().lower()
            if "error" in message or "fail" in message:
                raise WQBrainSubmissionError(f"Simulation failed: {payload}")
            time.sleep(max(1, int(self.config.brain_submit_poll_seconds)))
        raise WQBrainSubmissionError("Timed out waiting for WorldQuant BRAIN simulation to finish.")

    def _get_alpha(self, alpha_id: str) -> dict[str, Any]:
        response = self._request("GET", f"{API_BASE}/alphas/{alpha_id}")
        if response.status_code >= 400:
            raise WQBrainSubmissionError(f"Fetching alpha {alpha_id} failed: {response.status_code} {response.text[:300]}")
        payload = self._safe_json(response)
        if not isinstance(payload, dict):
            raise WQBrainSubmissionError(f"Unexpected alpha payload for {alpha_id}: {payload}")
        return payload

    def _submit_alpha(self, alpha_id: str) -> dict[str, Any]:
        response = self._request("POST", f"{API_BASE}/alphas/{alpha_id}/submit")
        if response.status_code == 404:
            return {"submitted": False, "status": "already_submitted", "checks": None}
        if response.status_code >= 400:
            raise WQBrainSubmissionError(f"Submit request failed for {alpha_id}: {response.status_code} {response.text[:300]}")

        poll_url = f"{API_BASE}/alphas/{alpha_id}/submit"
        deadline = time.time() + max(60, int(self.config.brain_submit_timeout_seconds))
        while time.time() < deadline:
            poll_response = self._request("GET", poll_url)
            if poll_response.status_code == 404:
                return {"submitted": False, "status": "already_submitted", "checks": None}
            if poll_response.content:
                payload = self._safe_json(poll_response)
                checks = payload.get("is", {}).get("checks") if isinstance(payload, dict) else None
                submitted = False
                if isinstance(checks, list):
                    submitted = any(
                        str(check.get("name")) == "SELF_CORRELATION" and str(check.get("result")) == "PASS"
                        for check in checks
                    )
                return {
                    "submitted": submitted,
                    "status": "submitted" if submitted else "submit_checks_failed",
                    "checks": checks,
                }
            time.sleep(max(1, int(self.config.brain_submit_poll_seconds)))
        raise WQBrainSubmissionError(f"Timed out waiting for submit checks for alpha {alpha_id}.")

    @staticmethod
    def _safe_json(response: requests.Response) -> dict[str, Any]:
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        return payload if isinstance(payload, dict) else {}

    @staticmethod
    def _normalize_checks(checks: Any) -> list[dict[str, Any]] | None:
        if not isinstance(checks, list):
            return None
        normalized: list[dict[str, Any]] = []
        for check in checks:
            if isinstance(check, dict):
                normalized.append({str(key): value for key, value in check.items()})
        return normalized or None

    @staticmethod
    def _extract_sub_universe_value(checks: Any) -> float | None:
        if not isinstance(checks, list):
            return None
        for check in checks:
            if not isinstance(check, dict):
                continue
            if str(check.get("name")) == "LOW_SUB_UNIVERSE_SHARPE":
                return _coerce_float(check.get("value"))
        return None


def _coerce_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
