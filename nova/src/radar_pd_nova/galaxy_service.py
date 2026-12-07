"""Galaxy-backed execution and recovery for the RADAR-PD NOVA client."""

from __future__ import annotations
from .tool_ids import tool_id, is_scientific_tool

import json
import hashlib
import os
import posixpath
import re
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping
from urllib.parse import urlsplit, urlunsplit

import requests
import yaml

from .configuration import config_from_contract, delivery_from_contract, dump_configuration
from .run_timing import galaxy_terminal_timestamp
from .result_loading import measure, subject, submit_context, transfer_slot, shared_transfers
from .facility import build_facility_export_path
from .models import (
    AnalysisConfig,
    AnalysisMode,
    CacheManifest,
    InputSelection,
    InputSource,
    ResultStatus,
    RunRecord,
    RunStatus,
    SubmissionPhase,
    SubmissionProgress,
    SubmissionSnapshot,
    UtilityActionRecord,
)

ANALYZE_TOOL_ID = tool_id("analyze")
CONFIGURE_TOOL_ID = tool_id("configure")
SNS_RESOLVER_TOOL_ID = tool_id("resolve_sns_input")
LIBRARY_BUILDER_TOOL_ID = tool_id("library_builder")
GPX_HANDOFF_TOOL_ID = tool_id("gpx_handoff")
COMPARE_SERIES_TOOL_ID = tool_id("compare_series")
RESULT_EXPLORER_TOOL_ID = tool_id("result_explorer")
GSASII_INTERACTIVE_TOOL_ID = tool_id("gsasii_interactive")
EXPORT_DATASETS_TOOL_ID = "neutrons_export"
RUN_NAME_PREFIX = "RADAR-PD NOVA"
SUBMISSION_ACK_TIMEOUT_SECONDS = float(os.getenv("RADAR_PD_SUBMISSION_ACK_TIMEOUT", "60"))
_RESULT_SUFFIXES = {
    "report": ".html", "summary": ".json", "pattern_observation": ".json", "state": ".json",
    "resolved_config": ".yaml", "input_manifest": ".json", "gpx_index": ".json",
    "results_archive": ".zip", "input_resolution_metadata": ".json", "console_output": ".txt",
}
_RESULT_COLLECTIONS = ("plots", "tables", "phases", "gpx_projects", "diagnostics")
_ARTIFACT_RECEIPT = ".radar-pd-artifacts.json"
_REFRESH_RECEIPT = ".radar-pd-refresh.json"

_INTERACTIVE_TOOL_IDS = frozenset({RESULT_EXPLORER_TOOL_ID, GSASII_INTERACTIVE_TOOL_ID})


class SubmissionDeferred(RuntimeError):
    """A live owner paused before a new POST; prepared inputs remain reusable."""


class SubmissionReceiptPending(SubmissionDeferred):
    """A previous POST may have succeeded; reconcile instead of posting again."""


class _AdmissionSignals:
    def __init__(self, cancelled, paused):
        self.cancelled, self.paused = cancelled, paused

    def is_set(self):
        return self.cancelled.is_set() or self.paused.is_set()

    def wait(self, timeout):
        deadline = time.monotonic() + timeout
        while not self.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            self.paused.wait(min(remaining, .1))
        return self.is_set()


def _redact_runner_secrets(text: str) -> str:
    # Some runner errors echo authenticated staging URLs. Retain the host,
    # status and useful path, but never persist their credential query values.
    return re.sub(r'(?i)([?&](?:job_key|api_key|access_token|token|key)=)[^\s&\'"<>]+',
                  r'\1[redacted]', text)


def _job_failure_message(stdout: str, stderr: str, dependency_error: str = "", *,
                         limit: int = 4000, fallback: str = "Galaxy reported an error") -> str:
    """Prefer a native terminal cause without discarding runner diagnostics.

    A failed native pipeline may write its structured FATAL line to stdout,
    followed by generic Pulsar missing-output errors on stderr. The original
    stdout/log remains available separately; this is a bounded display summary.
    """
    stdout,stderr,dependency_error=map(_redact_runner_secrets,(stdout,stderr,dependency_error))
    if dependency_error:
        return dependency_error[-limit:]
    fatal = None
    for match in re.finditer(r"(?m)^[ \t]*(\[FATAL\][^\r\n]*)", stdout):
        fatal = stdout[match.start(1):min(match.end(1), match.start(1) + limit)]
    if fatal is None:
        return (stderr or stdout or fallback)[-limit:]
    if not stderr:
        return fatal
    primary = fatal[:min(2000, max(1, limit // 2))]
    separator = "\n\nRunner stderr:\n"
    available = limit - len(primary) - len(separator)
    return primary + separator + stderr[-available:] if available > 0 else primary


def _interactive_pending_message(tool_id: str, *, running: bool = False,
                                 address_retry: bool = False) -> str:
    if running:
        name = "GSAS-II desktop" if tool_id == GSASII_INTERACTIVE_TOOL_ID else "interactive result viewer"
        if address_retry:
            return (f"Galaxy reports the {name} job is running, but its connection address "
                    "could not be checked. Retrying the same session; no replacement job was submitted.")
        return (f"Galaxy reports the {name} job is running. Waiting for its connection address; "
                "the container may still be starting or loading the selected project.")
    if tool_id == GSASII_INTERACTIVE_TOOL_ID:
        return (
            "Waiting for NDIP to allocate the GSAS-II desktop. If this lasts more than a few minutes, "
            "close an unused Galaxy Interactive Tool; session limits can delay startup."
        )
    return "Waiting for NDIP to allocate the interactive result viewer."


_DIFFRACTION_SUFFIXES = frozenset(
    {".dat", ".xye", ".xy", ".csv", ".txt", ".fxye", ".gsa", ".gsas", ".gss", ".xrdml", ".xml"}
)
_DIFFRACTION_EXTENSIONS = frozenset(suffix.lstrip(".") for suffix in _DIFFRACTION_SUFFIXES)

_UPLOAD_SUFFIX_POLICIES: dict[str, tuple[frozenset[str], str]] = {
    "diffraction data": (
        _DIFFRACTION_SUFFIXES,
        ".dat",
    ),
    "instrument profile": (frozenset({".instprm", ".prm", ".inst", ".ins"}), ".instprm"),
    "main phase CIF": (frozenset({".cif"}), ".cif"),
    "candidate library": (frozenset({".zip"}), ".zip"),
    "NeXus event file": (frozenset({".nxs", ".h5", ".hdf5"}), ".nxs"),
}

_REMOTE_ROLE_SUFFIXES: dict[str, frozenset[str]] = {
    "data": _DIFFRACTION_SUFFIXES,
    "instrument": frozenset({".instprm", ".prm", ".inst", ".ins"}),
    "cif": frozenset({".cif"}),
    "event": frozenset({".nxs", ".h5", ".hdf5"}),
}


def _upload_filename(source: Path, label: str) -> str:
    """Return a Galaxy filename that retains a meaningful scientific suffix.

    nova-trame's browser upload currently writes laptop files to an
    extensionless ``NamedTemporaryFile`` and exposes only that server path.
    Galaxy uses the supplied display filename while creating the HDA, so add
    a conservative type-specific suffix whenever the temporary basename no
    longer carries one of the extensions accepted by the corresponding form
    control. Server-selected files keep their original names unchanged.
    """

    name = source.name
    policy = _UPLOAD_SUFFIX_POLICIES.get(label)
    if policy is not None:
        accepted_suffixes, fallback_suffix = policy
        if source.suffix.lower() not in accepted_suffixes:
            name = f"{name}{fallback_suffix}"
    return f"RADAR-PD {label} | {name}"


def _galaxy_upload_file_type(dataset_name: str) -> str:
    """Return the Galaxy datatype needed by strict downstream tool inputs.

    Galaxy cannot reliably sniff strict downstream formats from NOVA's
    temporary upload paths. The display filename has already recovered the
    scientific suffix, so declare ZIP archives and GSAS-II projects
    explicitly. Other inputs retain Galaxy's normal automatic detection.
    """

    return {
        ".gpx": "gpx",
        ".zip": "zip",
    }.get(Path(dataset_name).suffix.lower(), "auto")


def _unregistered_gpx_datatype(error: Any) -> bool:
    """Recognize a definitive pre-dispatch rejection, never an uncertain upload."""
    if getattr(error, "status_code", None) != 400:
        return False
    body = getattr(error, "body", None)
    try:
        problem = json.loads(body) if isinstance(body, (bytes, str)) else body
    except (ValueError, TypeError):
        return False
    return bool(isinstance(problem, dict) and problem.get("err_code") == 400008
                and problem.get("err_msg") == "Requested extension 'gpx' unknown, cannot upload dataset.")


def _extract_results_archive(archive: Path, destination: Path) -> None:
    """Extract a RADAR-PD archive without allowing paths outside destination."""

    destination_root = destination.resolve()
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            target = (destination / member.filename).resolve()
            if target != destination_root and destination_root not in target.parents:
                raise ValueError(f"Unsafe path in RADAR-PD results archive: {member.filename}")
        handle.extractall(destination)


def _download_collection_archive(collection: Any, destination: Path) -> None:
    """Download and extract a Galaxy collection using Bioblend's archive contract."""

    archive = destination.parent / f".{destination.name}.zip"
    archive.unlink(missing_ok=True)
    destination.mkdir(parents=True, exist_ok=True)
    try:
        # nova-galaxy delegates to Bioblend, whose ``file_path`` argument is
        # the destination archive itself rather than an extraction directory.
        collection.download(str(archive))
        _extract_results_archive(archive, destination)
    finally:
        archive.unlink(missing_ok=True)


def _publish_staging_directory(staging: Path, destination: Path) -> None:
    """Publish a complete result directory despite short-lived file scanners.

    Windows can temporarily hold an extracted ZIP member open after the writer
    closes it. Retrying preserves the atomic directory swap in the common case;
    the copy fallback is limited to Windows and only runs after every retry.
    """

    delays = (0.05, 0.1, 0.2, 0.4, 0.8)
    last_error: PermissionError | None = None
    for attempt in range(len(delays) + 1):
        try:
            staging.replace(destination)
            return
        except PermissionError as exc:
            last_error = exc
            if attempt < len(delays):
                time.sleep(delays[attempt])
    if os.name != "nt":
        assert last_error is not None
        raise last_error
    shutil.copytree(staging, destination)
    shutil.rmtree(staging, ignore_errors=True)


def _replace_result_directory(staging: Path, destination: Path) -> None:
    """Retain the prior publication until a replacement succeeds, with rollback."""
    backup = destination.with_name(f".{destination.name}-{uuid.uuid4().hex}.backup")
    previous = destination.exists()
    if previous:
        destination.replace(backup)
    try:
        _publish_staging_directory(staging, destination)
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        if previous:
            backup.replace(destination)
        raise
    else:
        if previous:
            shutil.rmtree(backup, ignore_errors=True)


def _decode_parameter(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text or text[0] not in "[{\"":
        return value
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return value


def _parameter_items(value: Any, prefix: str = "") -> list[tuple[str, Any]]:
    """Flatten Galaxy's several job-parameter encodings without losing parent values."""

    decoded = _decode_parameter(value)
    items: list[tuple[str, Any]] = []
    if prefix:
        items.append((prefix, decoded))
    if isinstance(decoded, dict):
        if "name" in decoded and "value" in decoded:
            child = str(decoded["name"])
            path = f"{prefix}.{child}" if prefix else child
            items.extend(_parameter_items(decoded["value"], path))
        else:
            for key, child in decoded.items():
                path = f"{prefix}.{key}" if prefix else str(key)
                items.extend(_parameter_items(child, path))
    elif isinstance(decoded, list):
        for index, child in enumerate(decoded):
            path = f"{prefix}.{index}" if prefix else str(index)
            items.extend(_parameter_items(child, path))
    return items


def _normalized_parameter_path(value: str) -> str:
    return re.sub(r"[|/]+", ".", value).strip(".").lower()


def _parameter_value(parameters: Any, *suffixes: str) -> Any:
    normalized_suffixes = tuple(_normalized_parameter_path(item) for item in suffixes)
    for path, value in _parameter_items(parameters):
        normalized = _normalized_parameter_path(path)
        if any(normalized == suffix or normalized.endswith(f".{suffix}") for suffix in normalized_suffixes):
            return value
    return None


def _scalar(value: Any) -> Any:
    decoded = _decode_parameter(value)
    if isinstance(decoded, dict):
        for key in ("value", "values"):
            if key in decoded:
                return _scalar(decoded[key])
        return None
    if isinstance(decoded, list):
        return _scalar(decoded[0]) if decoded else None
    return decoded


def _text(value: Any) -> str | None:
    scalar = _scalar(value)
    if scalar is None:
        return None
    text = str(scalar).strip()
    return text if text and text not in {"None", "Not available."} else None


def _boolean(value: Any) -> bool | None:
    scalar = _scalar(value)
    if isinstance(scalar, bool):
        return scalar
    text = str(scalar).strip().lower() if scalar is not None else ""
    if text.startswith("--no-") or text in {"false", "no", "0", "off", "none", ""}:
        return False if text else None
    if text.startswith("--") or text in {"true", "yes", "1", "on"}:
        return True
    return None


def _number(value: Any, kind: type[int] | type[float]) -> int | float | None:
    scalar = _scalar(value)
    if scalar is None:
        return None
    try:
        return kind(scalar)
    except (TypeError, ValueError):
        return None


def _dataset_id(value: Any) -> str | None:
    decoded = _decode_parameter(value)
    if isinstance(decoded, dict):
        if decoded.get("id"):
            return str(decoded["id"])
        for key in ("value", "values", "dataset", "dataset_collection_instance"):
            if key in decoded:
                found = _dataset_id(decoded[key])
                if found:
                    return found
    elif isinstance(decoded, list):
        for child in decoded:
            found = _dataset_id(child)
            if found:
                return found
    return None


_CONSOLE_PROGRESS_STAGES = (
    (("final refinement", "gsas validation", "polish"), "Final refinement ranking", 88),
    (("512", "pattern scoring", "rerank"), "Pattern scoring", 72),
    (("pearson", "lattice nudge", "nudg"), "Lattice nudging", 55),
    (("coarse", "histogram", "ml rank"), "Candidate search", 35),
    (("main phase", "background", "signal"), "Signal and main-phase preparation", 18),
)


def stage_progress_is_known(stage: str, status: RunStatus) -> bool:
    """Whether a stage's percentage has evidence rather than a fallback value."""

    if status == RunStatus.OK:
        return True
    if status in {RunStatus.ERROR, RunStatus.CANCELLED}:
        return False
    return str(stage).strip().casefold() in {
        label.casefold() for _, label, _ in _CONSOLE_PROGRESS_STAGES
    }


def stage_from_console(
    text: str, status: RunStatus, *, galaxy_state: str | None = None,
) -> tuple[str, int]:
    """Infer a stable user-facing stage from the existing batch console log."""

    lowered = text.lower()
    if status == RunStatus.OK:
        return "Results ready", 100
    if status in {RunStatus.ERROR, RunStatus.CANCELLED}:
        return "Stopped", 100
    for needles, label, progress in _CONSOLE_PROGRESS_STAGES:
        if any(needle in lowered for needle in needles):
            return label, progress
    if status == RunStatus.RUNNING:
        return "Running on NDIP; stage details pending", 0
    if str(galaxy_state or "").strip().lower() == "queued":
        return "Queued on NDIP; waiting for a worker", 0
    return "Preparing inputs or scheduling", 0


def normalize_status(value: Any) -> RunStatus:
    text = str(getattr(value, "value", value)).lower()
    if any(token in text for token in ("finish", "ok", "complete")):
        return RunStatus.OK
    if any(token in text for token in ("error", "fail")):
        return RunStatus.ERROR
    if any(token in text for token in ("cancel", "delete", "stop")):
        return RunStatus.CANCELLED
    if "run" in text:
        return RunStatus.RUNNING
    return RunStatus.QUEUED


class GalaxyService:
    """Thin service around nova-galaxy plus read-only Galaxy REST endpoints."""

    def __init__(
        self,
        galaxy_url: str | None = None,
        galaxy_key: str | None = None,
        history_id: str | None = None,
        *,
        output_root: str | Path | None = None,
    ) -> None:
        self.galaxy_url = (galaxy_url or os.getenv("GALAXY_URL", "")).rstrip("/")
        self.galaxy_key = galaxy_key or os.getenv("GALAXY_API_KEY", "")
        self.history_id = history_id or os.getenv("HISTORY_ID", "")
        runtime_uid = getattr(os, "getuid", lambda: "user")()
        self.output_root = Path(output_root) if output_root is not None else (
            Path(tempfile.gettempdir()) / f"radar-pd-nova-{runtime_uid}-{os.getpid()}"
        )
        self.output_root.mkdir(parents=True, exist_ok=True)
        self._tools: dict[str, Any] = {}
        self._tool_input_names: dict[str,set[str]] = {}
        self._submissions: dict[str, RunRecord] = {}
        self._submission_cancel_events: dict[str, threading.Event] = {}
        self._active_submission_tokens: set[str] = set()
        self._lock = threading.RLock()
        self._result_download_slots = threading.BoundedSemaphore(4)
        self._result_prefetch_context = threading.local()
        self._checkpoint_uploads = None
        self._library_review_lock = threading.RLock()
        self._library_review_cache: dict[str,dict[str,Any]] = {}

    def staging_client(self):
        """Capture one actor/History for independent initial-input uploads.

        Each upload still opens its own short-lived nova-galaxy connection.
        Later edits to the application's service cannot redirect this batch.
        """
        return GalaxyService(self.galaxy_url, self.galaxy_key, self.history_id,
                             output_root=self.output_root)

    def inspect_library_review(self, dataset_id: str) -> dict[str,Any]:
        from .library_setup import inspect_library_review
        with self._library_review_lock:
            metadata=self._dataset_metadata(dataset_id)
            if metadata.get('state')!='ok':
                raise ValueError('Wait for the selected library archive to finish publishing before reviewing it')
            key=json.dumps([dataset_id,metadata.get('update_time'),metadata.get('file_size')])
            if key not in self._library_review_cache:
                with tempfile.TemporaryDirectory(prefix='radar-library-review-') as directory:
                    path=Path(directory)/'library.zip'
                    self._download_dataset(dataset_id,path)
                    self._library_review_cache[key]=inspect_library_review(path)
            return deepcopy(self._library_review_cache[key])

    def validate_connection(self) -> None:
        if not self.galaxy_url or not self.galaxy_key or not self.history_id:
            raise RuntimeError("GALAXY_URL, GALAXY_API_KEY, and HISTORY_ID are required")
        response = requests.get(
            f"{self.galaxy_url}/api/version",
            headers=self._headers,
            timeout=20,
        )
        response.raise_for_status()

    @property
    def _headers(self) -> dict[str, str]:
        return {"x-api-key": self.galaxy_key, "accept": "application/json"}

    @contextmanager
    def _store(self) -> Iterator[Any]:
        from nova.galaxy import Connection
        from nova.galaxy.data_store import Datastore

        connection = Connection(galaxy_url=self.galaxy_url, galaxy_key=self.galaxy_key)
        helper = connection.connect()
        store = Datastore(RUN_NAME_PREFIX, helper, self.history_id)
        helper.datastores.append(store)
        store.persist()
        try:
            yield store
        finally:
            helper.close()

    @staticmethod
    def _existing_dataset(dataset_id: str, store: Any, name: str) -> Any:
        try:
            from nova.galaxy import Dataset

            dataset = Dataset(name=name, force_upload=False)
        except ImportError:  # Lightweight test doubles may omit Dataset.
            from types import SimpleNamespace

            dataset = SimpleNamespace(name=name)
        dataset.id = dataset_id
        dataset.store = store
        return dataset

    @staticmethod
    def _upload_dataset(path: str, store: Any, label: str, *, wait_ready: bool = True) -> Any:
        from nova.galaxy import Dataset
        from bioblend import ConnectionError as GalaxyUploadError

        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"{label} does not exist: {source}")
        dataset_name = _upload_filename(source, label)
        galaxy_instance = store.nova_connection.galaxy_instance
        arguments = dict(path=str(source), history_id=store.history_id,
                         file_name=dataset_name, file_type=_galaxy_upload_file_type(dataset_name))
        try:
            upload_result = galaxy_instance.tools.upload_file(**arguments)
        except GalaxyUploadError as exc:
            if arguments["file_type"] != "gpx" or not _unregistered_gpx_datatype(exc):
                raise
            # Some NDIP configurations expose GPX tool inputs as binary without
            # registering the gpx upload datatype. The explicit 400008 rejection
            # creates no HDA; retry only this case with its accepted binary type.
            # Preserve the .gpx filename and bytes. Never retry a timeout or auth
            # failure, where an upload could already have been acknowledged.
            upload_result = galaxy_instance.tools.upload_file(**{**arguments, "file_type": "binary"})
        outputs = upload_result.get("outputs", []) if isinstance(upload_result, dict) else []
        if not outputs or not outputs[0].get("id"):
            raise RuntimeError(f"Galaxy did not return a dataset identifier after uploading {label}")

        dataset = Dataset(name=dataset_name, force_upload=False)
        dataset.id = str(outputs[0]["id"])
        dataset.store = store
        if wait_ready:
            galaxy_instance.datasets.wait_for_dataset(dataset.id)
        return dataset

    def upload_document(self, path: str | Path, *, label: str, wait_ready: bool = True) -> str:
        """Upload one provenance document into the active Galaxy history.

        This is intentionally a small public wrapper around the same upload
        path used by Analyze submissions.  Watch state therefore remains a
        Galaxy-owned dataset instead of being written into an experiment IPTS.
        """

        with self._store() as store:
            dataset = self._upload_dataset(str(path), store, label, wait_ready=wait_ready)
            return str(dataset.id)

    def upload_checkpoint_document(self, path, *, label, semantic_sha256=None, timeout=180.):
        """Keep an acknowledged checkpoint upload recoverable during queue stalls."""
        from .checkpoint_uploads import CheckpointUploads
        with self._lock:
            if self._checkpoint_uploads is None:
                def status(identifier, seconds):
                    response = requests.get(self.galaxy_url + '/api/datasets/' + identifier,
                                            headers=self._headers, timeout=seconds)
                    response.raise_for_status()
                    return response.json()
                self._checkpoint_uploads = CheckpointUploads(
                    lambda source, label: self.upload_document(source, label=label, wait_ready=False),
                    status,
                )
            uploads = self._checkpoint_uploads
        return uploads.save(path, label=label, semantic_sha256=semantic_sha256, timeout=timeout)

    def upload_checkpoint_json_document(self, payload, *, name, label):
        """Serialize a watch checkpoint and use its bounded acknowledged wait."""
        safe_name = re.sub(r'[^A-Za-z0-9_.-]+', '-', str(name)).strip('.-') or 'checkpoint.json'
        if not safe_name.endswith('.json'):
            safe_name += '.json'
        staging = self.output_root / 'provenance'
        staging.mkdir(parents=True, exist_ok=True)
        path = staging / (Path(safe_name).stem + '-' + uuid.uuid4().hex + '.json')
        try:
            path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
            return self.upload_checkpoint_document(path, label=label)
        finally:
            path.unlink(missing_ok=True)

    def tool_has_input(self,tool_id: str,name: str) -> bool:
        """Discover optional transport capabilities from the registered wrapper."""
        from urllib.parse import quote
        with self._lock:
            if tool_id not in self._tool_input_names:
                response=requests.get(self.galaxy_url+'/api/tools/'+quote(tool_id,safe=''),
                    headers=self._headers,params={'io_details':'true'},timeout=30)
                response.raise_for_status();document=response.json()
                if not isinstance(document,dict) or not isinstance(document.get('inputs'),list):
                    raise RuntimeError('Galaxy did not report the tool input contract')
                names = set()
                def visit(node):
                    if isinstance(node,dict):
                        if isinstance(node.get('name'),str):names.add(node['name'])
                        for value in node.values():visit(value)
                    elif isinstance(node,list):
                        for value in node:visit(value)
                visit(document['inputs'])
                self._tool_input_names[tool_id]=names
            return name in self._tool_input_names[tool_id]

    def stage_instrument_profile(self, path: str | Path, *, label: str) -> str:
        """Reuse an exact, ready History profile or queue it as an input.

        The marker only narrows the search. Compare actual bytes before reuse;
        an edited, failed, deleted, or still-processing HDA is not a cache hit.
        Checkpoints never use this path: their upload must finish durably.
        """
        content = Path(path).read_bytes()
        if len(content) > 1024 * 1024:
            raise ValueError("Instrument profile exceeds the supported metadata size")
        checksum = hashlib.sha256(content).hexdigest()
        marker = f"[input-sha256:{checksum}]"
        try:
            candidates = self.search_history_datasets(query=marker, limit=10, include_generated=True)
        except Exception:
            candidates = []  # History search is an optimization, never a requirement.
        for row in candidates:
            if row.get("state") != "ok" or not row.get("id"):
                continue
            try:
                metadata = self._dataset_metadata(str(row["id"]))
                if metadata.get("deleted") or metadata.get("purged") or metadata.get("state") != "ok":
                    continue
                text = self.load_text_document(str(row["id"]), max_bytes=1024 * 1024)
                if text.encode("utf-8") == content:
                    return str(row["id"])
            except Exception:
                continue
        return self.upload_document(path, label=f"{label} {marker}", wait_ready=False)

    def upload_json_document(self, payload: dict[str, Any], *, name: str, label: str,
                             wait_ready: bool = True) -> str:
        """Serialize and upload a JSON provenance document via owned staging."""

        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(name)).strip(".-") or "document.json"
        if not safe_name.lower().endswith(".json"):
            safe_name += ".json"
        staging = self.output_root / "provenance"
        staging.mkdir(parents=True, exist_ok=True)
        unique_name = f"{Path(safe_name).stem}-{uuid.uuid4().hex}{Path(safe_name).suffix}"
        path = staging / unique_name
        try:
            path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            if wait_ready:
                return self.upload_document(path, label=label)
            return self.upload_document(path, label=label, wait_ready=False)
        finally:
            path.unlink(missing_ok=True)

    def load_configuration_dataset(self, dataset_id: str) -> AnalysisConfig:
        """Load a reusable RADAR-PD configuration from Galaxy."""

        contract = self._dataset_document(str(dataset_id))
        if not contract:
            raise ValueError(f"Galaxy configuration dataset {dataset_id!r} is empty")
        return config_from_contract(contract)

    def load_text_document(self, dataset_id: str, *, max_bytes: int = 1048576) -> str:
        """Read a bounded text input without downloading an arbitrary large dataset."""
        with requests.get(f"{self.galaxy_url}/api/datasets/{dataset_id}/display",
                          headers=self._headers, params={"raw": "true"}, timeout=30, stream=True) as response:
            response.raise_for_status()
            chunks = bytearray()
            for chunk in response.iter_content(chunk_size=65536):
                chunks.extend(chunk)
                if len(chunks) > max_bytes:
                    raise ValueError("Text input exceeds the supported metadata size")
            return chunks.decode("utf-8")

    def load_json_document(self, dataset_id: str) -> dict[str, Any]:
        """Load one JSON/YAML provenance document from Galaxy History."""

        document = self._dataset_document(str(dataset_id))
        if not document:
            raise ValueError(f"Galaxy provenance dataset {dataset_id!r} is empty")
        return document

    def cache_pattern_observation(self, descriptor: dict, *, collection_id=None) -> dict:
        """Fetch only the checksum-addressed curve receipt, never a run archive."""
        from .scan_interpretation import MAX_BYTES, Pattern, load_pattern
        receipt = dict(descriptor)
        if collection_id:
            receipt["collection_id"] = str(collection_id)
        collection_id = collection_id or receipt.get("collection_id")
        receipt.pop("notice", None)
        checksum = str(receipt.get("sha256") or "")
        if not re.fullmatch(r"[0-9a-f]{64}", checksum) or receipt.get("name") != "Pattern_observation.json":
            raise ValueError("Pattern observation has no valid immutable receipt")
        destination = self.output_root / "observations" / f"{checksum}.json"
        validated=getattr(self,"_validated_pattern_cache",None)
        if validated is None:
            validated=self._validated_pattern_cache={}
        if destination.is_file():
            stat=destination.stat()
            stamp=(stat.st_size,stat.st_mtime_ns,receipt.get("source_gpx_sha256"))
            if validated.get(checksum)!=stamp:
                packet=load_pattern(destination, expected_sha256=checksum)
                Pattern.parse(packet)
                if packet.get("source_gpx_sha256")!=receipt.get("source_gpx_sha256"):
                    raise ValueError("Pattern observation belongs to a different fitted project")
                validated[checksum]=stamp
            return {**receipt, "local_path": str(destination)}
        dataset_id = receipt.get("dataset_id")
        if not dataset_id and collection_id:
            matches = [row for row in self.collection_elements(collection_id)
                       if row["name"] == receipt["name"]]
            if len(matches) != 1:
                raise ValueError("Pattern observation is missing or ambiguous in the result tables")
            dataset_id = matches[0]["id"]
        if not dataset_id:
            raise ValueError("Pattern observation dataset is not yet available")
        raw = self.load_text_document(str(dataset_id), max_bytes=MAX_BYTES).encode("utf-8")
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError("Pattern observation checksum disagrees with the published receipt")
        packet = json.loads(raw)
        Pattern.parse(packet)
        if packet.get("source_gpx_sha256") != receipt.get("source_gpx_sha256"):
            raise ValueError("Pattern observation belongs to a different fitted project")
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Concurrent restore/download workers may resolve the same immutable
        # observation. Each owns its temporary file before atomic publication.
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".partial",delete=False) as handle:
            temporary=Path(handle.name)
            handle.write(raw)
        try:
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        stat=destination.stat()
        validated[checksum]=(stat.st_size,stat.st_mtime_ns,receipt.get("source_gpx_sha256"))
        if len(validated)>10000:
            validated.pop(next(iter(validated)))
        return {**receipt, "dataset_id": str(dataset_id), "local_path": str(destination)}

    @staticmethod
    def _dataset_scientific_role(row: dict[str, Any]) -> tuple[str, bool]:
        name = str(row.get("name") or "").lower()
        extension = str(row.get("extension") or row.get("file_ext") or "").lower().lstrip(".")
        # Galaxy may sniff an uploaded ``.instprm`` or ``.dat`` as the
        # generic ``txt`` datatype.  The preserved scientific filename and
        # NOVA upload label are therefore more authoritative than datatype
        # alone for these input roles.
        preserved_name = name.rsplit("|", 1)[-1].strip()
        preserved_suffix = Path(preserved_name).suffix.lower().lstrip(".")
        # Native-worker packets, results and caches are generated artifacts,
        # not scientific inputs. Uploads have an extra RADAR-PD wrapper;
        # match only our exact reserved identities, preserving user ZIP names.
        internal_label = name.split("|", 1)[0].strip()
        if re.fullmatch(r"(?:radar-pd )?radar-pd (?:model inputs [a-f0-9]{64}|model [a-f0-9]{24} (?:results|console)|"
                        r"refinement (?:result bundle|console)|live packet [a-f0-9]{24}|"
                        r"live snapshot (?:result bundle|response cache|console))", internal_label):
            return "other", True
        generated_tokens = (
            "results archive",
            "analysis log",
            "radar-pd summary",
            "resolved config",
            "input manifest",
            "console output",
            "plot payload",
            "phase fractions",
            "gpx index",
            "result overview",
            "scientific result tables",
            "diagnostic plots",
            "handoff projects",
        )
        generated = any(token in name for token in generated_tokens)
        if preserved_suffix in {"instprm", "prm", "inst", "ins"} or "instrument profile" in name:
            return "instrument", generated
        if preserved_suffix == "cif" or extension == "cif":
            return "cif", generated
        if (preserved_suffix in {"yaml", "yml"} or extension in {"yaml", "yml"}) and (
            "config" in name or "radar" in name
        ):
            return "configuration", generated
        # The library builder uploads an intermediate ZIP containing the raw
        # CIF inputs before producing the portable database archive.  It is a
        # reproducibility artifact, not a searchable RADAR-PD library.
        if preserved_suffix == "zip" and (
            "cif source bundle" in name or preserved_name.endswith("_cif_sources.zip")
        ):
            return "other", True
        if (preserved_suffix == "zip" or extension == "zip") and not generated:
            return "candidate_library", False
        # Generated reports, logs, tables, and plot payloads can carry generic
        # text/CSV datatypes that are also accepted for diffraction uploads.
        # They are result artifacts, never compatible measurement inputs.
        if generated:
            return "other", True
        if preserved_suffix in {"nxs", "h5", "hdf5"} or extension in {"nxs", "h5", "hdf5"}:
            return "event", generated
        if preserved_suffix in _DIFFRACTION_EXTENSIONS or extension in _DIFFRACTION_EXTENSIONS:
            return "diffraction", generated
        return "other", True

    @classmethod
    def _history_dataset_item(cls, row: dict[str, Any]) -> dict[str, Any] | None:
        if row.get("history_content_type", "dataset") != "dataset" or row.get("deleted"):
            return None
        if str(row.get("state") or "ok") not in {"ok", "deferred"}:
            return None
        dataset_id = str(row.get("id") or "").strip()
        if not dataset_id:
            return None
        role, generated = cls._dataset_scientific_role(row)
        dataset_name = str(row.get("name") or row.get("hid") or "dataset")
        original_name = dataset_name.rsplit("|", 1)[-1].strip()
        if role == "candidate_library" and original_name.casefold() == "radar-pd portable custom library":
            original_name = "Legacy custom library (name unavailable)"
        update_time = str(row.get("update_time") or "")[:16].replace("T", " ")
        display_suffix = " · ".join(value for value in (update_time, dataset_id[:8]) if value)
        return {
            "id": dataset_id,
            "name": dataset_name,
            "display_name": f"{original_name} · {display_suffix}" if display_suffix else original_name,
            "extension": str(row.get("extension") or row.get("file_ext") or "data"),
            "state": str(row.get("state") or ""),
            "create_time": str(row.get("create_time") or ""),
            "update_time": str(row.get("update_time") or ""),
            "role": role,
            "generated": generated,
        }

    def history_dataset_item(self, dataset_id: str) -> dict[str, Any] | None:
        """Return one durable History dataset in the same shape as search results."""

        return self._history_dataset_item(self._dataset_metadata(str(dataset_id)))

    def search_history_datasets(
        self,
        *,
        query: str = "",
        limit: int = 100,
        offset: int = 0,
        include_generated: bool = False,
    ) -> list[dict[str, Any]]:
        """Page and search the active Galaxy history on the server."""

        if limit < 1 or offset < 0:
            return []
        params: dict[str, Any] = {
            "v": "dev",
            "limit": min(limit, 500),
            "offset": offset,
            "order": "update_time-dsc",
        }
        if query.strip():
            params.update({"q": "name-contains", "qv": query.strip()})
        response = requests.get(
            f"{self.galaxy_url}/api/histories/{self.history_id}/contents",
            headers=self._headers,
            params=params,
            timeout=30,
        )
        response.raise_for_status()
        page = response.json()
        if not isinstance(page, list):
            raise RuntimeError("Galaxy returned an invalid history-dataset response")
        result: list[dict[str, Any]] = []
        for row in page:
            if not isinstance(row, dict):
                continue
            item = self._history_dataset_item(row)
            if item is None or (item["generated"] and not include_generated):
                continue
            result.append(item)
        return result

    def list_remote_file_sources(self) -> list[dict[str, Any]]:
        """Return Galaxy file sources available to the current NDIP user.

        Galaxy applies the user's file-source authorization when this endpoint
        is called.  RADAR-PD never accepts a native server path from the
        browser; it retains the opaque ``gxfiles://`` URI until Galaxy imports
        the selected object into the active History.
        """

        response = requests.get(
            f"{self.galaxy_url}/api/remote_files/plugins",
            headers=self._headers,
            params={"browsable_only": "true"},
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list):
            raise RuntimeError("Galaxy returned an invalid remote-file-source response")
        sources: list[dict[str, Any]] = []
        for raw in payload:
            if not isinstance(raw, dict) or raw.get("browsable") is False:
                continue
            source_id = str(raw.get("id") or raw.get("plugin_id") or "").strip()
            uri_root = str(raw.get("uri_root") or raw.get("uri") or "").strip()
            if not uri_root and source_id:
                uri_root = f"gxfiles://{source_id}/"
            if not source_id or not uri_root.startswith("gxfiles://"):
                continue
            sources.append(
                {
                    "id": source_id,
                    "title": str(raw.get("label") or raw.get("name") or source_id),
                    "value": uri_root.rstrip("/") + "/",
                    "description": str(raw.get("doc") or raw.get("description") or ""),
                    "writable": bool(raw.get("writable", False)),
                }
            )
        return sorted(sources, key=lambda item: item["title"].lower())

    @staticmethod
    def remote_parent_uri(uri: str, root_uri: str) -> str:
        """Move one directory up without escaping the selected file source."""

        current = urlsplit(uri)
        root = urlsplit(root_uri)
        if current.scheme != "gxfiles" or (current.scheme, current.netloc) != (root.scheme, root.netloc):
            return root_uri.rstrip("/") + "/"
        root_path = root.path.rstrip("/") or "/"
        current_path = current.path.rstrip("/") or "/"
        parent = posixpath.dirname(current_path)
        if root_path != "/" and not (parent == root_path or parent.startswith(root_path + "/")):
            parent = root_path
        return urlunsplit((current.scheme, current.netloc, parent.rstrip("/") + "/", "", ""))

    def list_remote_files(self, target: str, *, role: str = "any") -> list[dict[str, Any]]:
        """List one Galaxy remote directory and apply scientific file filters."""

        if not target.startswith("gxfiles://"):
            raise ValueError("Remote file target must be a gxfiles:// URI")
        response = requests.get(
            f"{self.galaxy_url}/api/remote_files",
            headers=self._headers,
            params={"target": target, "format": "uri", "recursive": "false"},
            timeout=45,
        )
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, dict):
            payload = payload.get("entries") or payload.get("items") or []
        if not isinstance(payload, list):
            raise RuntimeError("Galaxy returned an invalid remote-directory response")
        accepted = _REMOTE_ROLE_SUFFIXES.get(role)
        entries: list[dict[str, Any]] = []
        for raw in payload:
            if not isinstance(raw, dict):
                continue
            kind_text = str(raw.get("class") or raw.get("kind") or raw.get("type") or "").lower()
            is_directory = kind_text in {"directory", "folder", "dir"} or bool(raw.get("is_directory"))
            uri = str(raw.get("uri") or raw.get("url") or raw.get("path") or "").strip()
            if not uri.startswith("gxfiles://"):
                continue
            name = str(raw.get("name") or Path(urlsplit(uri).path.rstrip("/")).name or uri)
            if not is_directory and accepted is not None and Path(name).suffix.lower() not in accepted:
                continue
            entries.append(
                {
                    "title": name,
                    "value": uri.rstrip("/") + "/" if is_directory else uri,
                    "kind": "directory" if is_directory else "file",
                    "size": raw.get("size"),
                }
            )
        return sorted(entries, key=lambda item: (item["kind"] != "directory", item["title"].lower()))

    def _import_remote_dataset(self, uri: str, label: str, *, wait_ready: bool = True) -> str:
        """Import an authorized Galaxy file-source URI into this History."""

        if not uri.startswith("gxfiles://"):
            raise ValueError(f"{label} is not a Galaxy remote-file URI")
        filename = Path(urlsplit(uri).path).name or label.replace(" ", "_")
        payload = {
            "history_id": self.history_id,
            "targets": [
                {
                    "destination": {"type": "hdas"},
                    "items": [
                        {
                            "src": "url",
                            "url": uri,
                            "name": f"RADAR-PD {label} | {filename}",
                            "ext": "auto",
                        }
                    ],
                }
            ],
        }
        response = requests.post(
            f"{self.galaxy_url}/api/tools/fetch",
            headers={**self._headers, "content-type": "application/json"},
            json=payload,
            timeout=60,
        )
        response.raise_for_status()
        result = response.json()
        outputs = result.get("outputs", []) if isinstance(result, dict) else []
        if not outputs or not outputs[0].get("id"):
            raise RuntimeError(f"Galaxy did not return a dataset after importing {label}")
        dataset_id = str(outputs[0]["id"])
        if not wait_ready:
            return dataset_id
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            status_response = requests.get(
                f"{self.galaxy_url}/api/datasets/{dataset_id}",
                headers=self._headers,
                timeout=30,
            )
            status_response.raise_for_status()
            state = str(status_response.json().get("state") or "").lower()
            if state in {"ok", "deferred"}:
                return dataset_id
            if state in {"error", "discarded", "failed"}:
                raise RuntimeError(f"Galaxy could not import {label} from the selected remote file")
            time.sleep(1)
        raise TimeoutError(f"Galaxy did not finish importing {label} within 10 minutes")

    def list_history_datasets(self, *, limit: int = 5000, page_size: int = 500) -> list[dict[str, Any]]:
        """Compatibility pagination API; new views should call search_history_datasets."""

        rows: list[dict[str, Any]] = []
        offset = 0
        while offset < limit:
            requested = min(page_size, limit - offset)
            page = self.search_history_datasets(
                limit=requested,
                offset=offset,
                include_generated=True,
            )
            rows.extend(page)
            if len(page) < requested:
                break
            offset += requested
        return rows

    def _job_details(self, uid: str, fallback: dict[str, Any] | None = None) -> dict[str, Any]:
        """Fetch the durable Galaxy job record used to recover a NOVA session."""

        with measure("job_metadata"):
            response = requests.get(
                f"{self.galaxy_url}/api/jobs/{uid}",
                headers=self._headers,
                params={"full": "true"},
                allow_redirects=False,
                timeout=30,
            )
            response.raise_for_status()
            payload = response.json()
        details = dict(fallback or {})
        if isinstance(payload, dict):
            details.update(payload)
        return details

    def job_output_ids(self, job_id: str) -> dict[str, str]:
        """Fetch authoritative dataset and collection associations for one job."""
        with measure("associations"):
            return self._fetch_job_output_ids(job_id)

    def _fetch_job_output_ids(self, job_id: str) -> dict[str, str]:

        response = requests.get(
            f"{self.galaxy_url}/api/jobs/{job_id}/outputs",
            headers=self._headers,
            timeout=30,
        )
        response.raise_for_status()
        output_ids = self._named_output_ids(response.json())
        collection_labels = {
            "plots": "Accepted fit and diagnostic plots",
            "tables": "Scientific result tables",
            "phases": "Candidate and refined phase CIFs",
            "gpx_projects": "GSAS-II handoff projects",
            "diagnostics": "RADAR-PD diagnostics",
        }
        missing = {name: label for name, label in collection_labels.items() if name not in output_ids}
        if missing:
            output_ids.update(self._history_job_collection_ids(job_id, expected=missing))
        return output_ids

    def _history_job_collection_ids(
        self,
        job_id: str,
        *,
        expected: dict[str, str],
        limit: int = 500,
    ) -> dict[str, str]:
        """Recover HDCAs when Galaxy's job-output endpoint omits collections.

        NDIP History collection records retain the encoded producing job ID as
        ``job_source_id``. Matching that ID avoids guessing from duplicate run
        names or collection labels.
        """

        found: dict[str, str] = {}
        page_size = 100
        offset = 0
        while offset < limit:
            requested = min(page_size, limit - offset)
            response = requests.get(
                f"{self.galaxy_url}/api/histories/{self.history_id}/contents",
                headers=self._headers,
                params={
                    "v": "dev",
                    "limit": requested,
                    "offset": offset,
                    "order": "update_time-dsc",
                    "q": "history_content_type-eq",
                    "qv": "dataset_collection",
                },
                timeout=30,
            )
            response.raise_for_status()
            page = response.json()
            if not isinstance(page, list):
                return found
            for row in page:
                if not isinstance(row, dict):
                    continue
                if row.get("history_content_type") != "dataset_collection" or row.get("deleted"):
                    continue
                if str(row.get("job_source_id") or "") != job_id:
                    continue
                implicit_name = str(row.get("implicit_output_name") or "")
                collection_name = str(row.get("name") or "")
                identifier = str(row.get("id") or "").strip()
                if not identifier:
                    continue
                for output_name, name_contains in expected.items():
                    if output_name in found:
                        continue
                    if implicit_name == output_name or name_contains.casefold() in collection_name.casefold():
                        found[output_name] = identifier
                        break
            if len(found) == len(expected):
                break
            if len(page) < requested:
                break
            offset += requested
        return found

    @staticmethod
    def _job_parameters(job: dict[str, Any]) -> Any:
        candidates = [job.get(key) for key in ("params", "parameters", "inputs", "job_inputs") if job.get(key)]
        if not candidates:
            return {}
        return candidates[0] if len(candidates) == 1 else candidates

    @staticmethod
    def _named_output_ids(value: Any) -> dict[str, str]:
        output_ids: dict[str, str] = {}
        decoded = _decode_parameter(value)
        if isinstance(decoded, dict):
            for name, item in decoded.items():
                identifier = _dataset_id(item)
                if identifier:
                    output_ids[str(name)] = identifier
        elif isinstance(decoded, list):
            for item in decoded:
                if not isinstance(item, dict):
                    continue
                name = item.get("name") or item.get("output_name") or item.get("label")
                identifier = _dataset_id(item)
                if name and identifier:
                    output_ids[str(name)] = identifier
        return output_ids

    def _job_output_ids(self, job: dict[str, Any]) -> dict[str, str]:
        output_ids: dict[str, str] = {}
        for key in ("outputs", "output_datasets", "output_collections"):
            output_ids.update(self._named_output_ids(job.get(key)))
        return output_ids

    @staticmethod
    def _public_input_dataset_ids(job: dict[str, Any]) -> dict[str, str]:
        """Read encoded HDA IDs from Galaxy's full job ``inputs`` map.

        Tool parameter JSON stores Galaxy's internal integer dataset IDs,
        while the public REST API requires encoded IDs. Full job details
        expose the encoded equivalents in ``inputs``; recovered runs must use
        those values when a saved configuration is reused.
        """

        inputs = _decode_parameter(job.get("inputs"))
        if not isinstance(inputs, dict):
            return {}
        aliases = (
            ("configuration", ("config_file",)),
            ("database_archive", ("database_archive",)),
            ("instrument", ("instrument_file",)),
            ("event_file", ("event_file",)),
            ("main_cif", ("main_cif",)),
            ("data", ("diffraction_pattern",)),
        )
        result: dict[str, str] = {}
        for parameter_name, item in inputs.items():
            normalized = str(parameter_name).replace("|", ".").lower()
            identifier = _dataset_id(item)
            if not identifier:
                continue
            for name, suffixes in aliases:
                if any(normalized.endswith(suffix) for suffix in suffixes):
                    result[name] = identifier
                    break
        return result

    def _dataset_document(self, dataset_id: str) -> dict[str, Any] | None:
        response = requests.get(
            f"{self.galaxy_url}/api/datasets/{dataset_id}/display",
            headers=self._headers,
            params={"raw": "true"},
            timeout=30,
        )
        response.raise_for_status()
        # Watch checkpoints and scientific summaries are JSON. PyYAML's
        # object-by-object parser is disproportionately expensive for large
        # histories; retain YAML support for portable analysis configurations.
        try:
            payload = json.loads(response.text)
        except json.JSONDecodeError:
            payload = yaml.safe_load(response.text)
        return payload if isinstance(payload, dict) else None

    def _dataset_download_url(self, dataset_id: str, *, metadata: Mapping[str, Any] | None = None) -> str:
        """Use Galaxy's file route, without forwarding credentials off-origin.

        The generic dataset display endpoint can stall for binary content.
        Prefer the advertised History download route for completed files.
        """
        identifier = str(dataset_id)
        if not re.fullmatch(r'[A-Za-z0-9_-]+', identifier):
            raise ValueError('Invalid Galaxy dataset identifier')
        if metadata is None:
            metadata = self._dataset_metadata(identifier)
        if metadata.get('id', identifier) != identifier:
            raise ValueError('Galaxy download metadata identifies a different dataset')
        advertised = metadata.get('download_url')
        if not advertised:
            # Completed collection elements already include their HDA and
            # History identities. Reuse that response rather than issuing a
            # second metadata GET per member merely to discover this route.
            history_id = metadata.get('history_id')
            if history_id is not None:
                if not isinstance(history_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', history_id):
                    raise ValueError('Invalid Galaxy dataset History identifier')
                return f'{self.galaxy_url}/api/histories/{history_id}/contents/{identifier}/display'
            return f'{self.galaxy_url}/api/datasets/{identifier}/display'
        if not isinstance(advertised, str):
            raise ValueError('Invalid Galaxy dataset download route')
        base = urlsplit(self.galaxy_url)
        route = urlsplit(advertised)
        if (route.scheme and route.scheme != base.scheme
                or route.netloc and route.netloc != base.netloc
                or route.query or route.fragment):
            raise ValueError('Galaxy dataset download must stay on the authenticated origin')
        prefix = re.escape(base.path.rstrip('/'))
        dataset = re.escape(identifier)
        allowed = (rf'{prefix}/api/histories/[A-Za-z0-9_-]+/contents/{dataset}/display',
                   rf'{prefix}/api/datasets/{dataset}/display')
        if not any(re.fullmatch(pattern, route.path) for pattern in allowed):
            raise ValueError('Galaxy download route does not identify the requested dataset')
        return urlunsplit((base.scheme, base.netloc, route.path, '', ''))

    def _download_dataset(self, dataset_id: str, destination: Path, *, maximum_bytes: int | None = None,
                          metadata: Mapping[str, Any] | None = None) -> None:
        """Download a durable Galaxy dataset without relying on a live Tool object."""

        if maximum_bytes is not None and (type(maximum_bytes) is not int or maximum_bytes < 1):
            raise ValueError('A download byte budget must be a positive integer')
        transfers, current_subject = shared_transfers()
        if (transfers is not None and (transfers.service is None or transfers.service is self)
                and current_subject in transfers.SUBJECTS):
            if metadata is None:
                metadata = self._dataset_metadata(dataset_id)
            if transfers.download(dataset_id, destination, metadata, maximum_bytes,
                    lambda target: self._download_dataset_raw(dataset_id, target,
                        maximum_bytes=(metadata['file_size'] if maximum_bytes is None else
                                       min(maximum_bytes, metadata['file_size'])),
                        metadata=metadata), subject=current_subject):
                return
        self._download_dataset_raw(dataset_id, destination, maximum_bytes=maximum_bytes, metadata=metadata)

    def _download_dataset_raw(self, dataset_id: str, destination: Path, *, maximum_bytes: int | None = None,
                              metadata: Mapping[str, Any] | None = None) -> None:
        url = self._dataset_download_url(dataset_id, metadata=metadata)
        with measure("response_headers"):
            response = requests.get(url, headers=self._headers,
                params={"raw": "true"}, timeout=120, stream=True)
        destination=Path(destination)
        temporary=destination.with_name(destination.name+'.'+uuid.uuid4().hex+'.partial')
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            count = 0
            with measure("response_body") as timing:
                response.raise_for_status()
                with temporary.open("xb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            count += len(chunk)
                            timing["bytes"] = count
                            if maximum_bytes is not None and count > maximum_bytes:
                                raise ValueError('Galaxy dataset exceeds its download byte budget')
                            handle.write(chunk)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
            close=getattr(response,'close',None)
            if callable(close):close()

    def _prefetch_results(self, items: dict[str, tuple[str, Path]], *, collections: bool = False) -> dict[str, Exception | None]:
        """Bound independent REST transfers across collectors in this session."""
        if not items:
            return {}
        def download(name: str, identifier: str, destination: Path) -> None:
            with subject(name), transfer_slot(self._result_download_slots):
                if collections:
                    self._download_collection(identifier, destination)
                else:
                    self._download_dataset(identifier, destination)
        outcomes: dict[str, Exception | None] = {}
        limit = getattr(self._result_prefetch_context, "limit", 4)
        with ThreadPoolExecutor(max_workers=min(limit, len(items)), thread_name_prefix="radar-results") as pool:
            futures = {submit_context(pool, download, name, *item): name for name, item in items.items()}
            for future in as_completed(futures):
                try:
                    future.result()
                    outcomes[futures[future]] = None
                except Exception as exc:
                    outcomes[futures[future]] = exc
        return outcomes

    def _download_collection(self, collection_id: str, destination: Path) -> None:
        """Read ready flat outputs directly, avoiding server archive-builder work.

        The caller's shared transfer semaphore bounds concurrent collections.
        Members stay serial within a collection, so this path adds no nested
        pools or multiplied network concurrency. Nested collections retain the
        Galaxy archive contract.
        """

        with measure("collection_metadata"):
            response = requests.get(
                f"{self.galaxy_url}/api/dataset_collections/{collection_id}",
                headers=self._headers, params={"view": "element"}, timeout=30,
            )
            response.raise_for_status()
            collection = response.json()
        elements = collection.get('elements') if isinstance(collection, dict) else None
        flat = (isinstance(collection, dict) and collection.get('collection_type') == 'list'
                and isinstance(elements, list) and len(elements) <= 2048
                and all(isinstance(row, dict) and row.get('element_type') == 'hda' for row in elements))
        if flat:
            if collection.get('populated_state') != 'ok' or collection.get('element_count') != len(elements):
                raise ValueError('Galaxy output collection is not completely populated yet')
            downloads = []
            names = set()
            for row in elements:
                item = row.get('object') or {}
                identifier = str(item.get('id') or '')
                name = str(row.get('element_identifier') or '')
                extension = str(item.get('file_ext') or item.get('extension') or '')
                if destination.name == 'gpx_projects' and extension in {'binary', 'data'}:
                    extension = 'gpx'
                if (not re.fullmatch(r'[A-Za-z0-9_-]+', identifier) or not name or name in {'.', '..'}
                        or len(name) > 240 or any(c in name for c in '/\\:')
                        or any(ord(c) < 32 for c in name)
                        or not re.fullmatch(r'[A-Za-z0-9_.-]+', extension)):
                    raise ValueError('Unsafe or incomplete Galaxy output collection member')
                if item.get('state') != 'ok':
                    raise ValueError('Galaxy output collection member is not ready')
                filename = name if name.lower().endswith('.' + extension.lower()) else name + '.' + extension
                if filename.casefold() in names:
                    raise ValueError('Galaxy output collection has colliding filenames')
                names.add(filename.casefold())
                downloads.append((identifier, destination / filename, item))
            destination.mkdir(parents=True, exist_ok=True)
            for identifier, target, metadata in downloads:
                self._download_dataset(identifier, target, metadata=metadata)
                expected_size = metadata.get('file_size')
                if type(expected_size) is int and expected_size >= 0 and target.stat().st_size != expected_size:
                    raise ValueError('Galaxy output collection member size changed during transfer')
            return

        archive = destination.parent / f".{destination.name}.zip"
        archive.unlink(missing_ok=True)
        destination.mkdir(parents=True, exist_ok=True)
        try:
            response = requests.get(
                f"{self.galaxy_url}/api/dataset_collections/{collection_id}/download",
                headers=self._headers,
                timeout=120,
                stream=True,
            )
            response.raise_for_status()
            with archive.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
            _extract_results_archive(archive, destination)
        finally:
            archive.unlink(missing_ok=True)

    def _dataset_metadata(self, dataset_id: str) -> dict[str, Any]:
        with measure("dataset_metadata"):
            response = requests.get(
                f"{self.galaxy_url}/api/datasets/{dataset_id}",
                headers=self._headers,
                timeout=30,
            )
            response.raise_for_status()
            payload = response.json()
        return payload if isinstance(payload, dict) else {}

    @staticmethod
    def _job_metric(job: dict[str, Any], name: str) -> str | None:
        metrics = job.get("job_metrics") or {}
        if isinstance(metrics, dict):
            return _text(metrics.get(name))
        if isinstance(metrics, list):
            for metric in metrics:
                if not isinstance(metric, dict):
                    continue
                metric_name = str(metric.get("name") or metric.get("metric_name") or "")
                if metric_name == name:
                    return _text(metric.get("value"))
        return None

    @staticmethod
    def _elements(value: Any) -> list[str]:
        decoded = _decode_parameter(value)
        if isinstance(decoded, list):
            return [str(item).strip() for item in decoded if str(item).strip()]
        text = _text(decoded)
        return re.split(r"[\s,]+", text) if text else []

    @staticmethod
    def _regions(value: Any) -> list[tuple[float, float]]:
        decoded = _decode_parameter(value)
        if isinstance(decoded, dict):
            decoded = decoded.get("regions") or decoded.get("values") or []
        if not isinstance(decoded, list):
            return []
        regions: list[tuple[float, float]] = []
        for item in decoded:
            if isinstance(item, dict):
                start = _number(item.get("start"), float)
                end = _number(item.get("end"), float)
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                start = _number(item[0], float)
                end = _number(item[1], float)
            else:
                continue
            if start is not None and end is not None and start < end:
                regions.append((float(start), float(end)))
        return regions

    def _config_from_parameters(self, parameters: Any) -> AnalysisConfig | None:
        sample_elements = self._elements(
            _parameter_value(parameters, "chemistry.sample_elements", "sample_elements")
        )
        if not sample_elements:
            return None

        kwargs: dict[str, Any] = {"sample_elements": sample_elements}
        text_fields = {
            "run_name": ("reproducibility.run_name", "run_name"),
            "mode": ("analysis.strategy.analysis_mode", "analysis.analysis_mode", "analysis_mode", "mode"),
            "radiation": ("measurement.radiation", "radiation"),
            "instrument_mode": ("measurement.instrument_mode", "instrument_mode"),
            "background_mode": ("background.background_mode", "background.mode", "background_mode"),
            "background_type": ("background.background_type", "background.type", "background_type"),
            "full_profile": ("analysis.strategy.full_profile", "full_profile"),
            "reference_window_mode": ("pattern.reference_window_mode", "reference_window_mode"),
        }
        for field, aliases in text_fields.items():
            value = _text(_parameter_value(parameters, *aliases))
            if value:
                kwargs[field] = value.lower() if field in {"mode", "radiation", "instrument_mode"} else value

        environment = self._elements(
            _parameter_value(parameters, "chemistry.environment_elements", "environment_elements")
        )
        kwargs["environment_elements"] = environment

        start = _number(_parameter_value(parameters, "pattern.fit_start", "fit_start"), float)
        end = _number(_parameter_value(parameters, "pattern.fit_end", "fit_end"), float)
        if start is not None and end is not None and start < end:
            kwargs["limits"] = (float(start), float(end))
        regions = self._regions(_parameter_value(parameters, "pattern.exclude_regions", "exclude_regions"))
        if regions:
            kwargs["exclude_regions"] = regions

        mask_presets = _decode_parameter(
            _parameter_value(parameters, "pattern.reference_mask_presets", "reference_mask_presets")
        )
        if isinstance(mask_presets, str):
            mask_presets = re.split(r"[,;\s]+", mask_presets.strip())
        if isinstance(mask_presets, list):
            kwargs["reference_mask_presets"] = [str(value) for value in mask_presets if str(value).strip()]

        denominators = _decode_parameter(
            _parameter_value(parameters, "magnetic.magnetic_denominators", "magnetic_denominators")
        )
        if isinstance(denominators, str):
            denominators = re.split(r"[,;\s]+", denominators.strip())
        if isinstance(denominators, list):
            parsed_denominators = [_number(value, int) for value in denominators]
            kwargs["magnetic_denominators"] = [value for value in parsed_denominators if value is not None]

        excluded = _decode_parameter(
            _parameter_value(parameters, "full.excluded_space_groups", "excluded_space_groups")
        )
        if isinstance(excluded, str):
            excluded = re.split(r"[,;\s]+", excluded.strip())
        if isinstance(excluded, list):
            parsed_excluded = [_number(value, int) for value in excluded]
            kwargs["excluded_space_groups"] = [value for value in parsed_excluded if value is not None]

        boolean_fields = {
            "reference_masks_enabled": ("pattern.reference_masks_enabled", "reference_masks_enabled"),
            "include_cu_kbeta": ("pattern.include_cu_kbeta", "include_cu_kbeta"),
            "main_prenudge": ("safeguards.main_prenudge", "main_prenudge"),
            "main_shadow_filter": ("safeguards.main_shadow_filter", "main_shadow_filter"),
            "cleanup_enabled": ("cleanup.cleanup_enabled", "cleanup_enabled"),
            "refine_u_iso": ("cleanup.refine_u_iso", "refine_u_iso"),
            "refine_positions": ("cleanup.refine_positions", "refine_positions"),
            "light_calibration_enabled": ("light_calibration.enabled", "light_calibration_enabled"),
            "magnetic_precheck": ("magnetic.magnetic_precheck", "magnetic_precheck"),
            "rapid_show_family_variants": ("rapid.show_family_variants", "show_family_variants"),
            "rapid_final_polish_enabled": ("rapid.final_polish_enabled", "final_polish_enabled"),
            "full_candidate_pruning": ("full.candidate_pruning", "full_candidate_pruning"),
        }
        for field, aliases in boolean_fields.items():
            value = _boolean(_parameter_value(parameters, *aliases))
            if value is not None:
                kwargs[field] = value

        number_fields: dict[str, tuple[type[int] | type[float], tuple[str, ...]]] = {
            "background_terms": (int, ("background.background_terms", "background.terms", "background_terms")),
            "magnetic_q_max": (float, ("magnetic.magnetic_q_max", "magnetic.q_max", "magnetic_q_max")),
            "reference_fixed_half_width": (float, ("pattern.reference_fixed_half_width", "reference_fixed_half_width")),
            "reference_fwhm_factor": (float, ("pattern.reference_fwhm_factor", "reference_fwhm_factor")),
            "reference_fractional_d_tolerance": (float, ("pattern.reference_fractional_d_tolerance", "reference_fractional_d_tolerance")),
            "reference_zero_tolerance": (float, ("pattern.reference_zero_tolerance", "reference_zero_tolerance")),
            "reference_min_half_width": (float, ("pattern.reference_min_half_width", "reference_min_half_width")),
            "reference_max_half_width": (float, ("pattern.reference_max_half_width", "reference_max_half_width")),
            "full_max_passes": (int, ("full.max_passes", "full_max_passes")),
            "full_min_phase_percent": (float, ("full.min_phase_percent", "full_min_phase_percent")),
            "full_top_n_ml": (int, ("full.top_n_ml", "full_top_n_ml")),
            "full_nudge_candidates": (int, ("full.nudge_candidates", "full_nudge_candidates")),
            "full_nudge_samples": (int, ("full.nudge_samples", "full_nudge_samples")),
            "full_nudge_representatives": (int, ("full.nudge_representatives", "full_nudge_representatives")),
            "full_compare_candidates": (int, ("full.compare_candidates", "full_compare_candidates")),
            "full_compare_cycles": (int, ("full.compare_cycles", "full_compare_cycles")),
            "full_cell_length_tolerance_pct": (float, ("full.cell_length_tolerance_pct", "full_cell_length_tolerance_pct")),
            "full_cell_angle_tolerance_deg": (float, ("full.cell_angle_tolerance_deg", "full_cell_angle_tolerance_deg")),
            "full_rwp_improvement_threshold": (float, ("full.rwp_improvement_threshold", "full_rwp_improvement_threshold")),
            "full_dedup_threshold": (float, ("full.dedup_threshold", "full_dedup_threshold")),
            "full_score_q_max": (float, ("full.score_q_max", "full_score_q_max")),
            "full_pearson_cell_min_r": (float, ("full.pearson_cell_min_r", "full_pearson_cell_min_r")),
            "full_lattice_tiebreak_score_tol": (float, ("full.lattice_tiebreak_score_tol", "full_lattice_tiebreak_score_tol")),
            "full_knee_min_points_hist": (int, ("full.knee_min_points_hist", "full_knee_min_points_hist")),
            "full_knee_min_relative_span": (float, ("full.knee_min_relative_span", "full_knee_min_relative_span")),
            "full_knee_keep_if_no_knee": (int, ("full.knee_keep_if_no_knee", "full_knee_keep_if_no_knee")),
            "full_knee_keep_at_most": (int, ("full.knee_keep_at_most", "full_knee_keep_at_most")),
            "rapid_phases_per_hypothesis": (int, ("rapid.phases_per_hypothesis", "phases_per_hypothesis")),
            "rapid_stage_output_limit": (int, ("rapid.stage_output_limit", "stage_output_limit")),
            "rapid_gsas_validation_limit": (int, ("rapid.gsas_validation_limit", "gsas_validation_limit")),
            "rapid_parallel_workers": (int, ("rapid.parallel_workers", "parallel_workers")),
        }
        for field, (kind, aliases) in number_fields.items():
            value = _number(_parameter_value(parameters, *aliases), kind)
            if value is not None:
                kwargs[field] = value
        try:
            config = AnalysisConfig(**kwargs)
            if "run_name" not in kwargs:
                config.run_name = ""
            return config
        except (TypeError, ValueError):
            return None

    def _config_from_job(
        self,
        job: dict[str, Any],
        parameters: Any,
        output_ids: dict[str, str],
        *,
        provenance: dict[str, Any] | None = None,
    ) -> AnalysisConfig | None:
        dataset_ids = [output_ids.get("resolved_config")]
        dataset_ids.append(self._public_input_dataset_ids(job).get("configuration") or _dataset_id(_parameter_value(parameters,
            "reproducibility.configuration_override.config_file", "configuration.config_file", "config_file")))
        for dataset_id in dataset_ids:
            if not dataset_id:
                continue
            try:
                payload = self._dataset_document(dataset_id)
                if payload and payload.get("$schema") == "radar-pd-config/v1":
                    config = config_from_contract(payload)
                    run_name = _text(_parameter_value(parameters, "reproducibility.run_name", "run_name"))
                    config.run_name = run_name or self._job_metric(job, "run_name") or ""
                    if provenance is not None:
                        provenance["configuration_dataset_id"] = dataset_id
                    return config
            except Exception:
                continue
        return self._config_from_parameters(parameters)

    @staticmethod
    def _input_dataset_ids(parameters: Any) -> dict[str, str]:
        aliases = {
            "data": ("data_inputs.input_source.diffraction_pattern", "input_source.data", "diffraction_pattern", "data"),
            "instrument": (
                "data_inputs.input_source.instrument_source.instrument_file",
                "input_source.instrument_source.instrument",
                "instrument_file",
            ),
            "main_cif": ("data_inputs.main_cif", "main_cif"),
            "database_archive": ("library.database.database_archive", "database.database_archive", "database_archive"),
            "event_file": ("data_inputs.input_source.event_file", "input_source.ipts_lookup.event_file", "event_file"),
            "configuration": ("reproducibility.configuration_override.config_file", "configuration.config_file", "config_file"),
        }
        result: dict[str, str] = {}
        for name, paths in aliases.items():
            identifier = _dataset_id(_parameter_value(parameters, *paths))
            if identifier:
                result[name] = identifier
        return result

    def _inputs_from_parameters(
        self,
        parameters: Any,
        public_dataset_ids: dict[str, str] | None = None,
        *,
        recover_delivery: bool = True,
        provenance: dict[str, Any] | None = None,
    ) -> InputSelection | None:
        dataset_ids = self._input_dataset_ids(parameters)
        dataset_ids.update(public_dataset_ids or {})
        source_kind = (
            _text(
                _parameter_value(
                    parameters,
                    "data_inputs.input_source.source_kind",
                    "input_source.source_kind",
                    "source_kind",
                )
            )
            or "history"
        ).lower()
        instrument_kind = (
            _text(
                _parameter_value(
                    parameters,
                    "data_inputs.input_source.instrument_source.kind",
                    "input_source.instrument_source.instrument_kind",
                    "instrument_kind",
                )
            )
            or ""
        ).lower()
        kwargs: dict[str, Any] = {
            "main_cif_dataset_id": dataset_ids.get("main_cif"),
            "database_dataset_id": dataset_ids.get("database_archive"),
        }
        config_dataset_id = dataset_ids.get("configuration")
        if config_dataset_id and recover_delivery:
            try:
                contract = self._dataset_document(config_dataset_id)
                if contract:
                    kwargs.update(delivery_from_contract(contract))
                    if provenance is not None:
                        provenance["delivery_dataset_id"] = config_dataset_id
            except Exception:
                # Scientific run recovery must remain available even if an old
                # configuration dataset cannot be read.
                pass
        if source_kind in {"history", "upload", "galaxy"}:
            kwargs.update(
                source=InputSource.GALAXY,
                data_dataset_id=dataset_ids.get("data"),
                instrument_dataset_id=dataset_ids.get("instrument"),
                use_builtin_cuka=instrument_kind in {"builtin", "builtin_cuka", "cuka"},
            )
        elif source_kind in {"event", "ipts_event"} or dataset_ids.get("event_file"):
            kwargs.update(
                source=InputSource.IPTS_EVENT,
                event_dataset_id=dataset_ids.get("event_file"),
                bank=_text(_parameter_value(parameters, "data_inputs.input_source.bank", "input_source.ipts_lookup.bank", "bank")),
            )
        else:
            kwargs.update(
                source=InputSource.IPTS_MANUAL,
                facility_root=_text(_parameter_value(parameters, "facility_root")) or "/SNS",
                instrument=_text(
                    _parameter_value(
                        parameters,
                        "data_inputs.input_source.instrument",
                        "input_source.ipts_lookup.instrument",
                        "ipts_lookup.instrument",
                    )
                ),
                ipts=_text(_parameter_value(parameters, "ipts_lookup.ipts", "ipts")),
                run_number=_number(_parameter_value(parameters, "run_number"), int),
                bank=_text(_parameter_value(parameters, "bank")),
            )
        try:
            return InputSelection(**kwargs)
        except (TypeError, ValueError):
            return None

    def _dataset_for_input(
        self,
        *,
        path: str | None,
        dataset_id: str | None,
        store: Any,
        label: str,
    ) -> Any | None:
        if dataset_id:
            return self._existing_dataset(dataset_id, store, label)
        if path:
            return self._upload_dataset(path, store, label)
        return None

    def create_submission_snapshot(
        self,
        config: AnalysisConfig,
        inputs: InputSelection,
        *,
        client_revision: int = 0,
        idempotency_token: str | None = None,
        output_profile: str = "full",
        prepared_dataset_ids: dict[str, str] | None = None,
    ) -> SubmissionSnapshot:
        """Capture the exact validated form values accepted for one click."""

        return SubmissionSnapshot(
            config=config.model_copy(deep=True),
            inputs=inputs.model_copy(deep=True),
            output_profile=output_profile,
            prepared_dataset_ids=dict(prepared_dataset_ids or {}),
            client_revision=client_revision,
            idempotency_token=idempotency_token or uuid.uuid4().hex,
            display_summary={
                "run_name": config.run_name,
                "mode": config.mode.value,
                "runtime_profile": config.full_profile if config.mode == AnalysisMode.FULL else "rapid",
                "final_refinements": str(config.rapid_gsas_validation_limit),
            },
        )

    def pending_record(self, snapshot: SubmissionSnapshot) -> RunRecord:
        """Return one stable pending record for an idempotency token."""

        with self._lock:
            existing = self._submissions.get(snapshot.idempotency_token)
            if existing is not None:
                return existing
            record = RunRecord(
                uid=f"pending-{snapshot.idempotency_token}",
                name=snapshot.config.run_name,
                mode=snapshot.config.mode,
                output_profile=snapshot.output_profile,
                history_id=self.history_id,
                status=RunStatus.UPLOADING,
                analysis_status=RunStatus.UPLOADING,
                result_status=ResultStatus.NOT_REQUESTED,
                stage="Validating",
                progress=1,
                config=snapshot.config.model_copy(deep=True),
                inputs=snapshot.inputs.model_copy(deep=True),
                idempotency_token=snapshot.idempotency_token,
                prepared_dataset_ids=dict(snapshot.prepared_dataset_ids),
                submission=SubmissionProgress(),
            )
            self._submissions[snapshot.idempotency_token] = record
            self._submission_cancel_events[snapshot.idempotency_token] = threading.Event()
            return record

    @staticmethod
    def _submission_label(key: str) -> tuple[SubmissionPhase, str]:
        return {
            "configuration": (SubmissionPhase.UPLOADING_CONFIGURATION, "Uploading configuration"),
            "data": (SubmissionPhase.UPLOADING_DATA, "Uploading diffraction data"),
            "instrument": (SubmissionPhase.UPLOADING_INSTRUMENT, "Uploading instrument profile"),
            "event_file": (SubmissionPhase.UPLOADING_DATA, "Uploading NeXus event data"),
            "main_cif": (SubmissionPhase.UPLOADING_OPTIONAL, "Uploading main-phase CIF"),
            "database_archive": (SubmissionPhase.UPLOADING_OPTIONAL, "Uploading candidate library"),
        }[key]

    def _emit_submission_progress(
        self,
        record: RunRecord,
        phase: SubmissionPhase,
        label: str,
        completed: int,
        total: int,
        callback: Callable[[RunRecord], None] | None,
    ) -> None:
        started = record.submission.started_utc if record.submission else datetime.now(timezone.utc).isoformat()
        try:
            elapsed = max(0.0, (datetime.now(timezone.utc) - datetime.fromisoformat(started)).total_seconds())
        except ValueError:
            elapsed = 0.0
        record.submission = SubmissionProgress(
            phase=phase,
            label=label,
            completed_items=completed,
            total_items=total,
            started_utc=started,
            elapsed_seconds=elapsed,
            galaxy_job_id=record.galaxy_job_id,
        )
        record.stage = label
        record.progress = min(5 + int(85 * completed / max(total, 1)), 90)
        record.updated_utc = datetime.now(timezone.utc).isoformat()
        if callback is not None:
            callback(record)

    def _upload_one(self, key: str, path: str, label: str) -> tuple[str, str]:
        # nova-galaxy connections are not thread safe. Each upload owns a
        # short-lived connection, allowing independent files to proceed in
        # parallel without sharing a Bioblend client or Datastore.
        with self._store() as store:
            # Galaxy schedules the analysis after these HDA dependencies are
            # ready. Waiting here holds a Live submission lane unnecessarily.
            # Provenance/checkpoint uploads retain the durable default above.
            dataset = self._upload_dataset(path, store, label, wait_ready=False)
            return key, str(dataset.id)

    def _import_one(self, key: str, uri: str, label: str) -> tuple[str, str]:
        return key, self._import_remote_dataset(uri, label, wait_ready=False)

    def _prepare_datasets(
        self,
        snapshot: SubmissionSnapshot,
        record: RunRecord,
        config_path: Path,
        callback: Callable[[RunRecord], None] | None,
    ) -> dict[str, str]:
        inputs = snapshot.inputs
        prepared = dict(record.prepared_dataset_ids)
        existing = {
            "data": inputs.data_dataset_id,
            "instrument": inputs.instrument_dataset_id,
            "main_cif": inputs.main_cif_dataset_id,
            "database_archive": inputs.database_dataset_id,
            "event_file": inputs.event_dataset_id,
        }
        prepared.update({key: str(value) for key, value in existing.items() if value})
        uploads: dict[str, tuple[str, str]] = {"configuration": (str(config_path), "configuration")}
        imports: dict[str, tuple[str, str]] = {}
        for key, path, label in (
            ("data", inputs.data_path, "diffraction data"),
            ("instrument", inputs.instrument_path, "instrument profile"),
            ("main_cif", inputs.main_cif_path, "main phase CIF"),
            ("database_archive", inputs.database_archive_path, "candidate library"),
            ("event_file", inputs.event_file_path, "NeXus event file"),
        ):
            if path and key not in prepared:
                uploads[key] = (path, label)
        for key, uri, label in (
            ("data", inputs.data_remote_uri, "diffraction data"),
            ("instrument", inputs.instrument_remote_uri, "instrument profile"),
            ("main_cif", inputs.main_cif_remote_uri, "main phase CIF"),
        ):
            if uri and key not in prepared:
                imports[key] = (uri, label)
        if "configuration" in prepared:
            uploads.pop("configuration", None)

        total = len(uploads) + len(imports) + len(prepared)
        completed = len(prepared)
        progress_lock = threading.Lock()
        if not uploads and not imports:
            return prepared
        first_key = next(
            (
                key
                for key in ("configuration", "data", "event_file", "instrument", "main_cif", "database_archive")
                if key in uploads or key in imports
            ),
            next(iter(uploads or imports)),
        )
        phase, label = self._submission_label(first_key)
        self._emit_submission_progress(record, phase, label, completed, total, callback)
        with ThreadPoolExecutor(max_workers=min(4, len(uploads) + len(imports)), thread_name_prefix="radar-input") as pool:
            futures = {
                pool.submit(self._upload_one, key, path, label): key
                for key, (path, label) in uploads.items()
            }
            futures.update(
                {
                    pool.submit(self._import_one, key, uri, label): key
                    for key, (uri, label) in imports.items()
                }
            )
            failures: list[Exception] = []
            for future in as_completed(futures):
                try:
                    key, dataset_id = future.result()
                except Exception as exc:
                    failures.append(exc)
                    continue
                with progress_lock:
                    prepared[key] = dataset_id
                    record.prepared_dataset_ids[key] = dataset_id
                    completed += 1
                    phase, label = self._submission_label(key)
                    self._emit_submission_progress(record, phase, label, completed, total, callback)
            if failures:
                raise failures[0]
        return prepared

    def _prepared_parameters(
        self,
        store: Any,
        snapshot: SubmissionSnapshot,
        prepared: dict[str, str],
    ) -> tuple[Any, InputSelection]:
        from nova.galaxy import Parameters

        config = snapshot.config
        inputs = snapshot.inputs.model_copy(deep=True)
        if 'database_archive' in prepared:
            from .library_setup import inspect_library_review, require_library_activation
            preview=(inspect_library_review(inputs.database_archive_path)
                     if inputs.database_archive_path else self.inspect_library_review(prepared['database_archive']))
            require_library_activation(preview,config.library_review)
        elif config.library_review:
            raise ValueError('Library review activation requires its selected archive')
        params = Parameters()
        if config.library_review:
            if not self.tool_has_input(ANALYZE_TOOL_ID,'library_review_activation'):
                raise ValueError('The installed Analyze tool does not support explicit occupancy policy activation. Use strict CIFs or a compatible Analyze wrapper and backend.')
            params.add_input(name="library|database|library_review_activation", value=json.dumps(config.library_review,sort_keys=True))
        params.add_input(name="measurement|radiation", value=config.radiation.value)
        params.add_input(name="measurement|instrument_mode", value=config.instrument_mode)
        params.add_input(name="chemistry|sample_elements", value=", ".join(config.sample_elements))
        params.add_input(name="chemistry|environment_elements", value=", ".join(config.environment_elements))
        params.add_input(name="analysis|strategy|analysis_mode", value=config.mode.value)
        params.add_input(name="reproducibility|configuration_override|config_kind", value="existing")
        # Native HDA references let Galaxy enforce pending-input dependencies.
        # nova-galaxy Dataset wrappers wait for readiness a second time during
        # Tool.submit, even when force_upload=False.
        config_ds = {"src": "hda", "id": prepared["configuration"]}
        params.add_input(name="reproducibility|configuration_override|config_file", value=config_ds)

        if inputs.source in {
            InputSource.UPLOAD,
            InputSource.GALAXY,
            InputSource.GALAXY_REMOTE,
            InputSource.IPTS_BROWSER,
        }:
            params.add_input(name="data_inputs|input_source|source_kind", value="history")
            if "data" not in prepared:
                raise ValueError("A diffraction pattern is required")
            data = {"src": "hda", "id": prepared["data"]}
            inputs.data_dataset_id = prepared["data"]
            params.add_input(name="data_inputs|input_source|diffraction_pattern", value=data)
            if inputs.use_builtin_cuka:
                params.add_input(name="data_inputs|input_source|instrument_source|kind", value="builtin_cuka")
            else:
                if "instrument" not in prepared:
                    raise ValueError("An instrument profile is required")
                instrument = {"src": "hda", "id": prepared["instrument"]}
                inputs.instrument_dataset_id = prepared["instrument"]
                params.add_input(name="data_inputs|input_source|instrument_source|kind", value="uploaded")
                params.add_input(name="data_inputs|input_source|instrument_source|instrument_file", value=instrument)
        else:
            params.add_input(name="data_inputs|input_source|source_kind", value=inputs.source.value)
            if inputs.source == InputSource.IPTS_EVENT:
                if "event_file" not in prepared:
                    raise ValueError("A NeXus event file is required")
                event = {"src": "hda", "id": prepared["event_file"]}
                inputs.event_dataset_id = prepared["event_file"]
                params.add_input(name="data_inputs|input_source|event_file", value=event)
                params.add_input(name="data_inputs|input_source|bank", value=inputs.bank)
            else:
                params.add_input(name="data_inputs|input_source|instrument", value=inputs.instrument)
                params.add_input(name="data_inputs|input_source|ipts", value=inputs.ipts)
                params.add_input(name="data_inputs|input_source|run_number", value=inputs.run_number)
                params.add_input(name="data_inputs|input_source|bank", value=inputs.bank)

        if "main_cif" in prepared:
            main_cif = {"src": "hda", "id": prepared["main_cif"]}
            inputs.main_cif_dataset_id = prepared["main_cif"]
            params.add_input(name="data_inputs|main_cif", value=main_cif)
        if "database_archive" in prepared:
            database = {"src": "hda", "id": prepared["database_archive"]}
            inputs.database_dataset_id = prepared["database_archive"]
            params.add_input(name="library|database|database_kind", value="custom")
            params.add_input(name="library|database|database_archive", value=database)
        else:
            params.add_input(name="library|database|database_kind", value="builtin")
        params.add_input(name="reproducibility|run_name", value=config.run_name)
        params.add_input(name="output_profile", value=snapshot.output_profile)
        return params, inputs

    def submit(self, config: AnalysisConfig, inputs: InputSelection) -> RunRecord:
        """Compatibility wrapper for a fully tracked immutable submission."""

        return self.submit_snapshot(self.create_submission_snapshot(config, inputs))

    def submit_snapshot(
        self,
        snapshot: SubmissionSnapshot,
        *,
        callback: Callable[[RunRecord], None] | None = None,
        before_submit: Callable[[], None] | None = None,
        admission_pause: threading.Event | None = None,
    ) -> RunRecord:
        """Prepare inputs concurrently and launch Analyze exactly once."""

        record = self.pending_record(snapshot)
        with self._lock:
            if record.provenance.get('submission_receipt_pending'):
                raise SubmissionReceiptPending("A prior Analyze request needs acknowledgement recovery")
            if record.galaxy_job_id or record.analysis_status in {RunStatus.QUEUED, RunStatus.RUNNING, RunStatus.OK}:
                return record
            if snapshot.idempotency_token in self._active_submission_tokens:
                return record
            self._active_submission_tokens.add(snapshot.idempotency_token)
        cancel_event = self._submission_cancel_events[snapshot.idempotency_token]
        config = snapshot.config
        inputs = snapshot.inputs
        record.status = RunStatus.UPLOADING
        record.analysis_status = RunStatus.UPLOADING
        record.message = ""
        submission_started = time.monotonic()
        self._emit_submission_progress(record, SubmissionPhase.VALIDATING, "Validating", 0, 1, callback)
        try:
            if admission_pause is not None and admission_pause.is_set():
                raise SubmissionDeferred("Live admission paused before Analyze")
            if inputs.use_builtin_cuka and (config.radiation.value != "xray" or config.instrument_mode == "tof"):
                raise ValueError("The built-in Cu K-alpha profile is only valid for X-ray CW data")
            work_dir = self.output_root / "submissions" / snapshot.idempotency_token
            work_dir.mkdir(parents=True, exist_ok=True)
            config_path = dump_configuration(
                config,
                work_dir / "radar_pd_config.yaml",
                inputs=snapshot.inputs,
            )
            preparation_started = time.monotonic()
            prepared = self._prepare_datasets(snapshot, record, config_path, callback)
            record.timings_seconds['input_preparation'] = time.monotonic()-preparation_started
            if cancel_event.is_set() or record.cancel_requested:
                record.status = RunStatus.CANCELLED
                record.analysis_status = RunStatus.CANCELLED
                self._emit_submission_progress(
                    record, SubmissionPhase.CANCELLED, "Submission cancelled before Analyze", len(prepared), len(prepared), callback
                )
                return record
            self._emit_submission_progress(
                record, SubmissionPhase.WAITING_FOR_GALAXY, "Waiting for Galaxy", len(prepared), len(prepared), callback
            )
            acknowledgement_started = time.monotonic()
            with self._store() as store:
                params, submitted_inputs = self._prepared_parameters(store, snapshot, prepared)
                from .native_job_admission import HistoryJobAdmission
                gate=HistoryJobAdmission(self)
                signal = _AdmissionSignals(cancel_event, admission_pause) if admission_pause is not None else cancel_event

                def check_dispatch():
                    if admission_pause is not None and admission_pause.is_set():
                        raise SubmissionDeferred("Live admission paused before Analyze")
                    if before_submit is not None:
                        before_submit()
                    if admission_pause is not None and admission_pause.is_set():
                        raise SubmissionDeferred("Live admission paused before Analyze")

                with gate.slot(ANALYZE_TOOL_ID,family_limit=gate.total_limit,cancel=signal):
                    uid, tool = self._submit_with_retry(
                        store,
                        params,
                        run_name=config.run_name,
                        config_dataset_id=prepared.get("configuration"),
                        **({"before_submit": check_dispatch} if before_submit is not None or admission_pause is not None else {}),
                        **({"hold_unacknowledged": True} if admission_pause is not None else {}),
                    )
            with self._lock:
                self._tools[uid] = tool
            record.galaxy_job_id = uid
            record.timings_seconds['job_acknowledgement'] = time.monotonic()-acknowledgement_started
            record.timings_seconds['submission_total'] = time.monotonic()-submission_started
            record.status = RunStatus.QUEUED
            record.analysis_status = RunStatus.QUEUED
            record.stage = "Waiting for compute"
            record.progress = 3
            record.input_dataset_ids = dict(prepared)
            record.prepared_dataset_ids = dict(prepared)
            record.config = config.model_copy(deep=True)
            record.inputs = submitted_inputs
            record.submission = SubmissionProgress(
                phase=SubmissionPhase.ACKNOWLEDGED,
                label="Galaxy job created",
                completed_items=len(prepared),
                total_items=len(prepared),
                started_utc=record.submission.started_utc if record.submission else datetime.now(timezone.utc).isoformat(),
                galaxy_job_id=uid,
            )
            if callback is not None:
                callback(record)
            return record
        except Exception as exc:
            from .native_job_admission import AdmissionUnavailable
            if isinstance(exc, SubmissionReceiptPending):
                record.provenance['submission_receipt_pending'] = True
                record.status = RunStatus.UPLOADING
                record.analysis_status = RunStatus.UPLOADING
                record.stage = "Waiting for Galaxy acknowledgement recovery"
                record.message = str(exc)
                raise
            if (isinstance(exc, SubmissionDeferred) or
                    isinstance(exc, AdmissionUnavailable) and admission_pause is not None and admission_pause.is_set()) and not cancel_event.is_set():
                record.status = RunStatus.UPLOADING
                record.analysis_status = RunStatus.UPLOADING
                record.stage = "Waiting for live admission to resume"
                record.message = ""
                raise SubmissionDeferred("Live admission paused before Analyze") from None
            if isinstance(exc,AdmissionUnavailable) and cancel_event.is_set():
                record.status=RunStatus.CANCELLED;record.analysis_status=RunStatus.CANCELLED
                self._emit_submission_progress(record,SubmissionPhase.CANCELLED,
                    'Submission cancelled before Analyze',len(record.prepared_dataset_ids),len(record.prepared_dataset_ids),callback)
                return record
            record.status = RunStatus.ERROR
            record.analysis_status = RunStatus.ERROR
            record.message = str(exc)
            self._emit_submission_progress(record, SubmissionPhase.ERROR, "Submission failed", 0, 1, callback)
            raise
        finally:
            with self._lock:
                self._active_submission_tokens.discard(snapshot.idempotency_token)

    def cancel_pending_submission(self, token: str) -> RunRecord | None:
        """Prevent a prepared pending submission from creating an Analyze job."""

        with self._lock:
            event = self._submission_cancel_events.get(token)
            record = self._submissions.get(token)
            if event is not None:
                event.set()
            if record is not None and not record.galaxy_job_id:
                record.cancel_requested = True
                record.stage = "Cancelling after current uploads"
            return record

    def create_dataset_collection(self, name: str, dataset_ids: list[str]) -> str:
        """Create a reusable Galaxy list collection from existing HDAs."""

        if not dataset_ids:
            raise ValueError("Select at least one Galaxy dataset")
        response = requests.post(
            f"{self.galaxy_url}/api/dataset_collections",
            headers={**self._headers, "content-type": "application/json"},
            json={
                "history_id": self.history_id,
                "collection_type": "list",
                "name": name,
                "element_identifiers": [
                    {"id": dataset_id, "src": "hda", "name": f"item_{index:03d}"}
                    for index, dataset_id in enumerate(dataset_ids, start=1)
                ],
            },
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
        identifier = payload.get("id") if isinstance(payload, dict) else None
        if not identifier:
            raise RuntimeError("Galaxy did not return a dataset collection identifier")
        return str(identifier)

    def submit_utility(
        self,
        *,
        tool_id: str,
        name: str,
        inputs: dict[str, Any],
        associated_run_uid: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> UtilityActionRecord:
        """Submit existing History references without starting an ingress job.

        These inputs need no upload. The SDK's generic runner invokes its
        ingestion tool even for an empty upload list, creating one unrelated
        job and a background polling thread per model batch. Use the same
        authenticated Galaxy tool endpoint directly and leave retries to the
        caller's durable dispatch ledger.
        """

        if tool_id == LIBRARY_BUILDER_TOOL_ID:
            inputs = dict(inputs)
            if str(inputs.get('reviewed_occupancy_excess') or '0') in {'0', '0.0'}:
                # Older wrappers have no policy fields. The omitted option is
                # strict by default, so never send unsupported zero/empty keys.
                inputs.pop('reviewed_occupancy_excess', None)
                inputs.pop('occupancy_review_note', None)
            elif not self.tool_has_input(tool_id,'reviewed_occupancy_excess'):
                raise ValueError('The installed Library Builder does not support reviewed occupancy rounding. Strict builds remain available; a compatible builder wrapper and backend are required.')

        resolved_inputs: dict[str, Any] = {}
        serialized_inputs: dict[str, Any] = {}
        for parameter_name, value in inputs.items():
            resolved = value
            if (
                isinstance(value, list)
                and value
                and all(isinstance(item, dict) and item.get("dataset_id") for item in value)
            ):
                dataset_ids = [str(item["dataset_id"]) for item in value]
                resolved = [{"src": "hda", "id": dataset_id} for dataset_id in dataset_ids]
                serialized_inputs[parameter_name] = [
                    {"dataset_id": dataset_id} for dataset_id in dataset_ids
                ]
            elif isinstance(value, dict) and value.get("dataset_id"):
                dataset_id = str(value["dataset_id"])
                resolved = {"src": "hda", "id": dataset_id}
                serialized_inputs[parameter_name] = {"dataset_id": dataset_id}
            elif isinstance(value, dict) and value.get("collection_id"):
                collection_id = str(value["collection_id"])
                resolved = {"src": "hdca", "id": collection_id}
                serialized_inputs[parameter_name] = {"collection_id": collection_id}
            else:
                serialized_inputs[parameter_name] = value
            resolved_inputs[parameter_name] = resolved
        from .native_job_admission import HistoryJobAdmission,operation_from_inputs
        is_scientific = is_scientific_tool(tool_id)
        gate = HistoryJobAdmission(self) if is_scientific else None
        # Workflow-specific controls still bound their own queues. This final
        # admission point accounts for other RADAR-PD workflows sharing the
        # History and serializes the check+POST inside this viewer.
        from .preparation_limits import CPU_TRAINING_TOOL_ID,CUDA_TRAINING_TOOL_ID,TRAINING_OPERATION,TRAINING_JOBS
        operation=(operation_from_inputs(self,inputs)
            if tool_id in {CPU_TRAINING_TOOL_ID,CUDA_TRAINING_TOOL_ID} else None)
        if tool_id==CUDA_TRAINING_TOOL_ID and operation!=TRAINING_OPERATION:
            raise ValueError('The CUDA producer accepts only captured structural training')
        family_limit=TRAINING_JOBS if operation==TRAINING_OPERATION else (gate.total_limit if gate else 1)
        with gate.slot(tool_id, family_limit=family_limit, cancel=cancel_event,operation=operation) if gate else nullcontext():
            if cancel_event is not None and cancel_event.is_set():
                from .native_job_admission import AdmissionUnavailable
                raise AdmissionUnavailable('Scientific submission paused before dispatch')
            response = requests.post(
                f"{self.galaxy_url}/api/tools",
                headers={**self._headers, "content-type": "application/json"},
                json={"history_id": self.history_id, "tool_id": tool_id, "inputs": resolved_inputs},
                timeout=60,
                allow_redirects=False,
            )
        response.raise_for_status()
        payload = response.json()
        jobs = payload.get("jobs") if isinstance(payload, dict) else None
        if (not isinstance(jobs, list) or len(jobs) != 1
                or not isinstance(jobs[0], dict) or not isinstance(jobs[0].get("id"), str)
                or not jobs[0]["id"].strip()):
            # A malformed acknowledgment is not proof that the POST failed.
            # Do not retry here, especially for model/recipe dispatches.
            raise RuntimeError("Galaxy did not acknowledge exactly one utility job; recover its dispatch before retrying")
        uid = jobs[0]["id"]
        return UtilityActionRecord(
            uid=f"utility-{uuid.uuid4().hex}",
            tool_id=tool_id,
            name=name,
            associated_run_uid=associated_run_uid,
            inputs=serialized_inputs,
            galaxy_job_id=uid,
            status=RunStatus.QUEUED,
        )

    def submit_results_export(
        self,
        record: RunRecord,
        *,
        archive_dataset_id: str,
    ) -> tuple[UtilityActionRecord, str]:
        """Delegate one completed result archive to NDIP's authenticated exporter.

        The export tool is routed by NDIP to its UCAMS-aware analysis-cluster
        execution destination. RADAR-PD supplies only an HDA reference and a
        validated facility path; it never handles a UCAMS password, OIDC token,
        SSH key, or host credential.
        """

        inputs = record.inputs
        if inputs is None:
            raise ValueError("The run has no persisted input selection")
        run_token = re.sub(r"[^A-Za-z0-9_. -]+", "-", record.name).strip(" .-") or "radar-pd-run"
        suffix = (record.galaxy_job_id or record.uid).replace("pending-", "")[:8]
        destination = build_facility_export_path(
            inputs.facility_root,
            str(inputs.instrument or ""),
            str(inputs.ipts or ""),
            str(inputs.publish_directory or ""),
            f"{run_token}-{suffix}",
        )
        action = self.submit_utility(
            tool_id=EXPORT_DATASETS_TOOL_ID,
            name="Publish RADAR-PD results to IPTS",
            inputs={
                "series_0|input_mode|input_mode_collection": False,
                "series_0|input_mode|input": {"dataset_id": archive_dataset_id},
                "series_0|input_mode|export_path": destination,
            },
            associated_run_uid=record.uid,
        )
        return action, destination

    def refresh_utility(self, action: UtilityActionRecord) -> UtilityActionRecord:
        if not action.galaxy_job_id:
            return action
        job = self._job_details(action.galaxy_job_id)
        action.status = normalize_status(job.get("state"))
        dependency_error = self._failed_input_message(job) if str(job.get("state")) == "paused" else ""
        if dependency_error:
            action.status = RunStatus.ERROR
        action.outputs.update(self._job_output_ids(job))
        stdout = next((str(job[key]) for key in ("stdout", "tool_stdout", "job_stdout")
                       if job.get(key) and str(job[key]).strip()), "")
        stderr = next((str(job[key]) for key in ("stderr", "tool_stderr", "job_stderr")
                       if job.get(key) and str(job[key]).strip()), "")
        if action.status == RunStatus.ERROR:
            # Native tools redirect their traceback to the declared console
            # output. Galaxy's process stdout/stderr can both be empty.
            console_id = action.outputs.get("console_output")
            if not stdout and not stderr and isinstance(console_id, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", console_id):
                try:
                    stdout = self.load_text_document(console_id, max_bytes=262144)
                except (requests.RequestException, ValueError, UnicodeError):
                    pass  # Preserve the job identity and existing fallback.
            exit_code = job.get("exit_code")
            exit_note = "" if exit_code is None else f" (exit code {exit_code})"
            missing = ("No stdout, stderr, or exit code was available." if exit_code is None
                       else "No stdout or stderr was available.")
            fallback = (f"Galaxy job {action.galaxy_job_id} ended with an error{exit_note}. "
                        f"{missing} Open the job details in Galaxy.")
            action.message = _job_failure_message(stdout, stderr, dependency_error,
                                                  limit=2000, fallback=fallback)
        if action.tool_id in _INTERACTIVE_TOOL_IDS and action.status in {RunStatus.RUNNING, RunStatus.OK}:
            try:
                response = requests.get(
                    f"{self.galaxy_url}/api/entry_points",
                    headers=self._headers,
                    params={"job_id": action.galaxy_job_id},
                    timeout=30,
                )
                response.raise_for_status()
                entries = response.json()
                if isinstance(entries, list) and entries:
                    entry = entries[0]
                    action.entrypoint_id = str(entry.get("id") or entry.get("entry_point_id") or "") or None
                    target = entry.get("target") or entry.get("url") or entry.get("access_url")
                    active = bool(entry.get("active"))
                    if active and target:
                        action.outputs["launch_url"] = str(target)
                        action.interactive_was_ready = True
                        action.status = RunStatus.RUNNING
                        action.message = (
                            "GSAS-II session is ready"
                            if action.tool_id == GSASII_INTERACTIVE_TOOL_ID
                            else "Result Explorer is ready"
                        )
                    elif action.status == RunStatus.OK and not active:
                        action.outputs.pop("launch_url", None)
                        if action.tool_id == GSASII_INTERACTIVE_TOOL_ID:
                            action.message = "GSAS-II session closed. Check Galaxy History for its saved project output; unsaved changes may be unavailable."
                        else:
                            action.status = RunStatus.ERROR
                            action.message = stderr[-2000:] or "Result Explorer stopped before its NDIP entry point became active"
                    elif action.status == RunStatus.RUNNING and (not active or not target):
                        action.outputs.pop("launch_url", None)
                        action.message = ("Galaxy reports this interactive job is running, but its previously active connection is unavailable. Checking the same job; no replacement was submitted. Check Galaxy History for saved outputs."
                                          if action.interactive_was_ready else _interactive_pending_message(action.tool_id, running=True))
                elif action.status == RunStatus.RUNNING:
                    action.outputs.pop("launch_url", None)
                    action.message = ("Galaxy reports this interactive job is running, but its previously active connection is unavailable. Checking the same job; no replacement was submitted. Check Galaxy History for saved outputs."
                                      if action.interactive_was_ready else _interactive_pending_message(action.tool_id, running=True))
                elif action.status == RunStatus.OK and action.tool_id == RESULT_EXPLORER_TOOL_ID:
                    action.status = RunStatus.ERROR
                    action.message = stderr[-2000:] or "Result Explorer stopped before its NDIP entry point became active"
            except Exception:
                if action.status == RunStatus.RUNNING:
                    action.message = (_interactive_pending_message(action.tool_id, running=True, address_retry=True)
                                      if not action.outputs.get("launch_url") else
                                      "The existing interactive connection could not be rechecked. Its link may be stale; checking the same Galaxy job without submitting a replacement.")
        action.updated_utc = datetime.now(timezone.utc).isoformat()
        return action

    def save_configuration(self, config: AnalysisConfig, *, associated_run_uid: str | None = None) -> UtilityActionRecord:
        """Persist the exact validated radar-pd-config/v1 document in History."""

        work_dir = self.output_root / "utilities" / uuid.uuid4().hex
        config_path = dump_configuration(config, work_dir / f"{config.run_name}_radar_pd_config.yaml")
        with self._store() as store:
            dataset = self._upload_dataset(str(config_path), store, "configuration")
        return UtilityActionRecord(
            uid=f"utility-{uuid.uuid4().hex}",
            tool_id=CONFIGURE_TOOL_ID,
            name="Save reusable configuration",
            associated_run_uid=associated_run_uid,
            inputs={"schema": "radar-pd-config/v1"},
            status=RunStatus.OK,
            outputs={"config_output": str(dataset.id)},
            message="Validated configuration saved to Galaxy History",
        )

    def collection_elements(self, collection_id: str) -> list[dict[str, str]]:
        response = requests.get(
            f"{self.galaxy_url}/api/dataset_collections/{collection_id}",
            headers=self._headers,
            params={"view": "element"},
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
        elements = payload.get("elements") if isinstance(payload, dict) else []
        result: list[dict[str, str]] = []
        for element in elements or []:
            obj = element.get("object") or {}
            identifier = obj.get("id") or element.get("id")
            if identifier:
                result.append(
                    {
                        "id": str(identifier),
                        "name": str(element.get("element_identifier") or obj.get("name") or "artifact"),
                    }
                )
        return result

    def _find_acknowledged_job(self, run_name: str, config_dataset_id: str | None) -> str | None:
        """Find a just-created job after the client lost its acknowledgement."""

        response = requests.get(
            f"{self.galaxy_url}/api/jobs",
            headers=self._headers,
            params={
                "history_id": self.history_id,
                "tool_id": ANALYZE_TOOL_ID,
                "order": "update_time-dsc",
                "limit": 30,
            },
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
        for summary in payload if isinstance(payload, list) else []:
            uid = str(summary.get("id") or "")
            if not uid:
                continue
            try:
                job = self._job_details(uid, summary)
            except Exception:
                continue
            parameters = self._job_parameters(job)
            candidate_name = _text(_parameter_value(parameters, "reproducibility.run_name", "run_name"))
            candidate_config = self._public_input_dataset_ids(job).get("configuration") or _dataset_id(
                _parameter_value(
                    parameters,
                    "reproducibility.configuration_override.config_file",
                    "configuration_override.config_file",
                    "config_file",
                )
            )
            if candidate_name == run_name and (not config_dataset_id or candidate_config == config_dataset_id):
                return uid
        return None

    def _submit_analysis(self, store: Any, params: Any) -> tuple[str, Any]:
        """Acknowledge the job once; Live/REST owns subsequent status polling.

        Tool.run(wait=False) starts another long-lived polling thread. It also
        relinks/waits on Dataset wrappers. All inputs here are already native
        HDA references, so use the public tool endpoint and retain a recovery
        handle without starting that second monitor.
        """
        from nova.galaxy import Tool

        response = requests.post(
            f"{self.galaxy_url}/api/tools", headers=self._headers,
            json={"tool_id": ANALYZE_TOOL_ID, "history_id": self.history_id, "inputs": params.inputs},
            timeout=SUBMISSION_ACK_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()
        jobs = payload.get("jobs") or []
        if not jobs or not jobs[0].get("id"):
            raise RuntimeError("Galaxy accepted the request but did not return a job identifier")
        uid = str(jobs[0]["id"])
        tool = Tool(id=ANALYZE_TOOL_ID)
        tool.assign_id(uid, store)
        return uid, tool

    def _submit_with_retry(
        self,
        store: Any,
        params: Any,
        *,
        attempts: int = 3,
        run_name: str | None = None,
        config_dataset_id: str | None = None,
        before_submit: Callable[[], None] | None = None,
        hold_unacknowledged: bool = False,
    ) -> tuple[str, Any]:
        """Start the Analyze tool run, retrying on transient Galaxy submission failures.

        Check for an accepted job after a lost acknowledgement before
        retrying, retaining the exact run and configuration identity across
        attempts. Transient service failures use a bounded retry count.
        """

        from nova.galaxy import Tool

        def acknowledged():
            try:
                uid = self._find_acknowledged_job(run_name, config_dataset_id) if run_name else None
            except Exception:
                uid = None
            if not uid:
                return None
            tool = Tool(id=ANALYZE_TOOL_ID)
            tool.assign_id(uid, store)
            return uid, tool

        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            if attempt > 1 and before_submit is not None:
                # A prior POST may have succeeded while its receipt was not
                # visible. Stopping new work must not discard that job.
                receipt = acknowledged()
                if receipt is not None:
                    return receipt
            if before_submit is not None:
                # Revalidate after dataset preparation, admission waits and
                # any lost-acknowledgement retry delay, before each new POST.
                try:
                    before_submit()
                except Exception as exc:
                    if attempt > 1:
                        # The guard itself can await metadata reads. The
                        # acknowledgement may have appeared during that wait.
                        receipt = acknowledged()
                        if receipt is not None:
                            return receipt
                        if isinstance(exc, SubmissionDeferred):
                            raise SubmissionReceiptPending("A prior Analyze request needs acknowledgement recovery") from None
                    raise
            try:
                uid, tool = self._submit_analysis(store, params)
            except Exception as exc:
                last_error = exc
                receipt = acknowledged()
                if receipt is not None:
                    return receipt
                if hold_unacknowledged:
                    raise SubmissionReceiptPending("A prior Analyze request needs acknowledgement recovery") from None
                if attempt < attempts:
                    time.sleep(2.0 * attempt)
                    continue
                raise
            return uid, tool
        raise last_error or RuntimeError("Galaxy submission failed for an unknown reason")

    @staticmethod
    def _wait_for_submission(tool: Any) -> str:
        """Wait only for Galaxy to acknowledge an async NOVA submission.

        NOVA starts ``Tool.run(wait=False)`` in a background thread. The tool
        UID is assigned after Galaxy accepts ``run_tool``, so reading it on the
        next line races that thread. This wait ends as soon as the UID exists;
        it does not wait for the scientific job to finish.
        """

        deadline = time.monotonic() + SUBMISSION_ACK_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            uid = tool.get_uid()
            if uid:
                return str(uid)
            try:
                status = tool.get_full_status()
            except Exception:
                status = None
            state = getattr(status, "state", None)
            state_value = str(getattr(state, "value", state) or "").lower()
            if state_value in {"error", "canceled", "cancelled"}:
                details = getattr(status, "details", None) or {}
                message = details.get("message") if isinstance(details, dict) else None
                raise RuntimeError(message or f"Galaxy submission failed with status {state_value}")
            time.sleep(0.1)
        return ""

    def _recover_tool(self, uid: str) -> Any:
        from nova.galaxy import Tool

        with self._lock:
            if uid in self._tools:
                return self._tools[uid]
        with self._store() as store:
            tool = Tool(id=ANALYZE_TOOL_ID)
            tool.assign_id(uid, store)
            with self._lock:
                self._tools[uid] = tool
            return tool

    def _failed_input_message(self, job: dict[str, Any]) -> str:
        """Explain a paused job only when one input has actually failed."""
        for name, identifier in self._named_output_ids(job.get("inputs")).items():
            try:
                metadata = self._dataset_metadata(identifier)
            except Exception:
                continue
            if metadata.get("deleted") or metadata.get("purged") or metadata.get("state") in {"error", "discarded", "failed"}:
                return f"Galaxy could not prepare the {name.rsplit('|', 1)[-1]} input ({metadata.get('state') or 'deleted'}). Review the input in History before retrying."
        return ""

    def refresh(self, record: RunRecord) -> RunRecord:
        # Galaxy's REST job record is authoritative for both recovered and
        # newly submitted runs. Some nova-galaxy releases leave their cached
        # Job at QUEUED after Galaxy reports the terminal ``ok`` state. Never
        # fall back to that stale object: a temporary REST error must leave the
        # last known state intact instead of regressing an OK run to QUEUED.
        if not record.galaxy_job_id:
            return record
        job = self._job_details(record.galaxy_job_id)
        status = normalize_status(job.get("state"))
        stdout = str(job.get("stdout") or job.get("tool_stdout") or job.get("job_stdout") or "")
        stderr = str(job.get("stderr") or job.get("tool_stderr") or job.get("job_stderr") or "")
        parameters = self._job_parameters(job)
        output_ids = self._job_output_ids(job)
        public_input_ids = self._public_input_dataset_ids(job)
        dependency_error = ""
        paused = str(job.get("state") or "").lower() == "paused"
        if paused:
            # Galaxy pauses dependents of a failed/cancelled upload instead of
            # changing their state to error. Surface that failure and release
            # the Live slot; a manually paused job remains queued/recoverable.
            dependency_error = self._failed_input_message(job)
            if dependency_error:
                status = RunStatus.ERROR
        record.output_dataset_ids.update(output_ids)
        record.input_dataset_ids.update(self._input_dataset_ids(parameters))
        record.input_dataset_ids.update(public_input_ids)
        recovered_config = None
        known_config = record.config is not None and (
            record.idempotency_token or record.provenance.get("configuration_dataset_id"))
        if not known_config:
            recovered_config = self._config_from_job(job, parameters, output_ids, provenance=record.provenance)
        elif status == RunStatus.OK:
            # Keep the immutable submitted/recovered configuration while a job
            # runs. Output HDAs already exist then, but are not readable yet.
            # Inspect a completed resolved configuration once; failed downloads
            # remain retryable and never replace the known settings with defaults.
            resolved_id = output_ids.get("resolved_config")
            if resolved_id and record.provenance.get("resolved_configuration_checked") != resolved_id:
                try:
                    payload = self._dataset_document(resolved_id)
                    if payload and payload.get("$schema") == "radar-pd-config/v1":
                        recovered_config = config_from_contract(payload)
                        recovered_config.run_name = record.config.run_name
                    record.provenance["resolved_configuration_checked"] = resolved_id
                except Exception:
                    pass
        if recovered_config is not None:
            record.config = recovered_config
            record.mode = recovered_config.mode
            if recovered_config.run_name:
                record.name = recovered_config.run_name
        recover_delivery = record.inputs is None or not (
            record.idempotency_token or record.provenance.get("delivery_dataset_id"))
        recovered_inputs = self._inputs_from_parameters(parameters, public_input_ids,
            recover_delivery=recover_delivery, provenance=record.provenance)
        if recovered_inputs is not None:
            if recover_delivery and record.inputs is not None and record.provenance.get("delivery_dataset_id"):
                # A recovered input may initially have used defaults while its
                # configuration was still processing. Adopt its durable delivery
                # settings once, without changing a submitted click-time snapshot.
                record.inputs = recovered_inputs
            record.inputs = self._merge_recovered_inputs(record.inputs, recovered_inputs)
        stage, progress = stage_from_console(stdout, status, galaxy_state=job.get("state"))
        if paused and not dependency_error:
            stage = "Galaxy job paused"
            record.message = "Galaxy paused this job. Review or resume it in History."
        record.status = status
        record.analysis_status = status
        record.stage = stage
        record.progress = progress
        record.console_tail = _redact_runner_secrets(stdout)[-12000:]
        record.updated_utc = datetime.now(timezone.utc).isoformat()
        record.galaxy_terminal_utc = galaxy_terminal_timestamp(job) or record.galaxy_terminal_utc
        if status == RunStatus.ERROR:
            record.message = _job_failure_message(stdout, stderr, dependency_error)
        return record

    @staticmethod
    def _merge_recovered_inputs(
        current: InputSelection | None,
        recovered: InputSelection,
    ) -> InputSelection:
        """Merge runtime Galaxy IDs without losing click-time facility intent."""

        if current is None:
            return recovered
        merged = current.model_copy(deep=True)
        for field in (
            "data_dataset_id",
            "instrument_dataset_id",
            "main_cif_dataset_id",
            "database_dataset_id",
            "event_dataset_id",
        ):
            value = getattr(recovered, field)
            if value:
                setattr(merged, field, value)
        return merged

    def cancel(self, uid: str) -> None:
        self._recover_tool(uid).stop()

    def recent_runs(self, *, limit: int = 50, configuration_dataset_id: str | None = None,
                    known_terminal_job_states: Mapping[str, str] | None = None) -> list[RunRecord]:
        """Recover RADAR-PD Analyze jobs directly from the active Galaxy history."""

        known_terminal = dict(known_terminal_job_states or {})
        response = requests.get(
            f"{self.galaxy_url}/api/jobs",
            headers=self._headers,
            params={"history_id": self.history_id, "tool_id": ANALYZE_TOOL_ID, "order": "update_time-dsc", "limit": limit},
            timeout=30,
        )
        response.raise_for_status()
        records: list[RunRecord] = []
        for summary in response.json():
            uid = str(summary.get("id") or "")
            if not uid:
                continue
            # The caller already owns these terminal records. Confirm their
            # current terminal state in this fresh listing before avoiding
            # per-job/config hydration; active or unreported states
            # still take the full recovery path.
            expected_state = known_terminal.get(uid)
            if expected_state in {"ok", "error"} and str(summary.get("state") or "").lower() == expected_state:
                continue
            try:
                job = self._job_details(uid, summary)
            except Exception:
                job = dict(summary)
            public_input_ids = self._public_input_dataset_ids(job)
            if configuration_dataset_id and public_input_ids.get("configuration") != configuration_dataset_id:
                # A large shared History may contain hundreds of other runs.
                # Reject their immutable input identity before fetching and
                # rebuilding their configuration, outputs and result records.
                continue
            state = normalize_status(job.get("state"))
            parameters = self._job_parameters(job)
            output_ids = self._job_output_ids(job)
            provenance: dict[str, Any] = {}
            config = self._config_from_job(job, parameters, output_ids, provenance=provenance)
            inputs = self._inputs_from_parameters(parameters, public_input_ids, provenance=provenance)
            parameter_name = _text(_parameter_value(parameters, "reproducibility.run_name", "run_name"))
            run_name = config.run_name if config is not None and config.run_name else parameter_name
            run_name = run_name or self._job_metric(job, "run_name")
            command = str(job.get("command_line") or job.get("command") or "")
            if not run_name:
                match = re.search(r"--run-name\s+(?:'([^']+)'|\"([^\"]+)\"|(\S+))", command)
                run_name = next((group for group in match.groups() if group), uid) if match else uid
            mode_text = _text(
                _parameter_value(parameters, "analysis.strategy.analysis_mode", "analysis.analysis_mode", "analysis_mode")
            )
            # Jobs created before output profiles were added do not carry this
            # parameter. Treat them as ordinary full-result runs instead of
            # failing History recovery for the entire interactive session.
            output_profile_text = (_text(_parameter_value(parameters, "output_profile")) or "").lower()
            output_profile = "monitor" if output_profile_text == "monitor" else "full"
            if config is not None:
                mode = config.mode
            elif mode_text and mode_text.lower() in {item.value for item in AnalysisMode}:
                mode = AnalysisMode(mode_text.lower())
            else:
                mode = AnalysisMode.RAPID if "rapid" in command.lower() else AnalysisMode.FULL
            created = str(job.get("create_time") or job.get("created_utc") or datetime.now(timezone.utc).isoformat())
            updated = str(job.get("update_time") or job.get("updated_utc") or created)
            records.append(
                RunRecord(
                    uid=uid,
                    galaxy_job_id=uid,
                    name=run_name,
                    mode=mode,
                    output_profile=output_profile,
                    history_id=self.history_id,
                    status=state,
                    analysis_status=state,
                    stage=stage_from_console("", state, galaxy_state=job.get("state"))[0],
                    progress=stage_from_console("", state, galaxy_state=job.get("state"))[1],
                    created_utc=created,
                    updated_utc=updated,
                    galaxy_terminal_utc=galaxy_terminal_timestamp(job),
                    input_dataset_ids={**self._input_dataset_ids(parameters), **public_input_ids},
                    output_dataset_ids=output_ids,
                    config=config,
                    inputs=inputs,
                    provenance=provenance,
                )
            )
        return records

    @staticmethod
    def _read_cache_manifest(destination: Path) -> CacheManifest | None:
        path = destination / ".radar-pd-cache.json"
        if not path.is_file():
            return None
        try:
            return CacheManifest.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _current_cache_manifest(self, record: RunRecord) -> CacheManifest | None:
        job_id = record.galaxy_job_id
        archive_id = record.output_dataset_ids.get("results_archive")
        if not job_id or not archive_id:
            return None
        try:
            metadata = self._dataset_metadata(archive_id)
        except Exception:
            metadata = {}
        raw_size = metadata.get("file_size", metadata.get("size"))
        try:
            size = int(raw_size) if raw_size is not None else None
        except (TypeError, ValueError):
            size = None
        return CacheManifest(
            job_id=job_id,
            archive_dataset_id=archive_id,
            archive_size=size,
            archive_update_time=str(metadata.get("update_time") or metadata.get("updated_utc") or "") or None,
        )

    @staticmethod
    def _cache_is_current(cached: CacheManifest | None, current: CacheManifest | None, destination: Path) -> bool:
        if cached is None or current is None or not destination.is_dir():
            return False
        return (
            cached.adapter_version == current.adapter_version
            and cached.job_id == current.job_id
            and cached.archive_dataset_id == current.archive_dataset_id
            and (current.archive_size is None or cached.archive_size == current.archive_size)
            and (not current.archive_update_time or cached.archive_update_time == current.archive_update_time)
            and (any(destination.rglob("*.plotdata.json"))
                 or bool(GalaxyService._read_artifact_receipt(destination)))
        )

    @staticmethod
    def _read_artifact_receipt(root: Path) -> dict[str, Any]:
        try:
            value = json.loads((root / _ARTIFACT_RECEIPT).read_text(encoding="utf-8"))
            if (value.get("schema") == "radar-pd-cache-artifacts/v1"
                    and isinstance(value.get("complete"), dict)
                    and isinstance(value.get("members"), dict)
                    and isinstance(value.get("failures"), dict)):
                return value
        except (OSError, ValueError, AttributeError):
            pass
        return {}

    @staticmethod
    def _artifact_available(receipt: dict, name: str, identifier: str, root: Path) -> bool:
        if receipt.get("complete", {}).get(name) != identifier:
            return False
        members = receipt.get("members", {}).get(name)
        if not isinstance(members, list) or any(not isinstance(path, str) for path in members):
            return False
        base = root.resolve()
        if any(not (base / path).resolve().is_relative_to(base) or not (base / path).is_file()
               for path in members):
            return False
        return (root / name).is_dir() if name in _RESULT_COLLECTIONS else bool(members)

    @staticmethod
    def _has_result_artifacts(root: Path) -> bool:
        return ((root / "summary.json").is_file() or (root / "ndip/summary.json").is_file()
                or any(root.rglob("*.plotdata.json")) or any(root.rglob("*.gpx")))

    def _result_cache_needs_collection(self, record: RunRecord, root: Path) -> bool:
        if (root / _REFRESH_RECEIPT).is_file():
            return True
        receipt = self._read_artifact_receipt(root)
        if receipt.get("failures"):
            return True
        if not receipt:
            # Older caches lack per-output receipts. Recover missing unique
            # published collections without doing any I/O in the renderer.
            return any(record.output_dataset_ids.get(name) and not (root / name).is_dir()
                       for name in ("tables", "phases", "gpx_projects"))
        archive = record.output_dataset_ids.get("results_archive")
        archive_ready = bool(archive and self._artifact_available(receipt, "results_archive", archive, root))
        return any(not self._artifact_available(receipt, name, identifier, root)
                   for name, identifier in record.output_dataset_ids.items()
                   if name in (*_RESULT_SUFFIXES, *_RESULT_COLLECTIONS)
                   and not (archive_ready and name in ("plots", "diagnostics")))

    def repair_result_cache(self, record: RunRecord) -> RunRecord:
        """Background-only repair of missing declared outputs and display masks."""
        root = record.local_output_dir
        if root is None or self._result_cache_needs_collection(record, root):
            return self.collect_results(record)
        self._ensure_plot_observation(record, root)
        return record

    def collect_results_for_display(self, record: RunRecord, *, force: bool = False) -> RunRecord:
        """Leave transfer capacity for a foreground fit while enriching its cache."""
        previous = getattr(self._result_prefetch_context, "limit", 4)
        self._result_prefetch_context.limit = 2
        try:
            return self.collect_results(record, force=force)
        finally:
            self._result_prefetch_context.limit = previous

    def collect_results(self, record: RunRecord, *, force: bool = False) -> RunRecord:
        """Collect the canonical archive without changing scientific job state on failure."""

        job_id = record.galaxy_job_id or record.uid
        destination = self.output_root / "runs" / job_id
        staging = destination.parent / f".{job_id}-{uuid.uuid4().hex}.partial"
        # Result collection only begins after Galaxy has completed Analyze.
        # Old recovered records may not carry the new analysis_status field.
        record.analysis_status = RunStatus.OK
        record.status = RunStatus.OK
        record.result_status = ResultStatus.COLLECTING
        current_manifest = None
        try:
            known_outputs = {}
            try:
                job = self._job_details(job_id)
                known_outputs = self._job_output_ids(job)
                record.output_dataset_ids.update(known_outputs)
            except Exception:
                pass
            try:
                # Monitor publications declare only plots and GPX collections.
                # When the authoritative full job already includes both, a
                # broad History scan for deliberately absent tables/CIFs/logs
                # cannot add a required output. Preserve the legacy lookup
                # whenever either association is missing.
                complete_monitor = (record.output_profile == "monitor"
                                    and {"summary", "plots", "gpx_projects"} <= known_outputs.keys())
                if not complete_monitor:
                    record.output_dataset_ids.update(self.job_output_ids(job_id))
            except Exception:
                pass

            current_manifest = self._current_cache_manifest(record) or CacheManifest(
                job_id=job_id, archive_dataset_id=record.output_dataset_ids.get("results_archive", "legacy-no-archive"))
            cached_manifest = self._read_cache_manifest(destination)
            receipt = self._read_artifact_receipt(destination)
            same_cache = self._cache_is_current(cached_manifest, current_manifest, destination)
            changed_output = any(record.output_dataset_ids.get(name) not in (None, identifier)
                                 for name, identifier in receipt.get("complete", {}).items())
            reuse = not (force or changed_output or (destination / _REFRESH_RECEIPT).exists()) and same_cache
            if reuse and receipt and not self._result_cache_needs_collection(record, destination):
                self._ensure_plot_observation(record, destination)
                record.cache_manifest = cached_manifest
                record.output_dir = str(destination)
                record.result_status = ResultStatus.READY
                record.status = record.analysis_status or RunStatus.OK
                record.stage = "Results ready"
                record.progress = 100
                record.message = ""
                return record

            outputs = None
            try:
                # Modern jobs expose durable REST associations. Reconstructing
                # a nova-galaxy Tool opens/persists a datastore and cannot add
                # value for these jobs; keep that I/O for legacy jobs only.
                if not (record.output_dataset_ids.get('summary') or record.output_dataset_ids.get('results_archive')):
                    tool = self._recover_tool(job_id)
                    outputs = tool.get_results()
            except Exception:
                # Recovered sessions should use durable dataset IDs. The Tool
                # object is retained only as a fallback for older Galaxy jobs.
                outputs = None
            if reuse:
                shutil.copytree(destination, staging)
            else:
                staging.mkdir(parents=True)
            complete = {name: identifier for name, identifier in receipt.get("complete", {}).items()
                        if reuse and self._artifact_available(receipt, name, identifier, staging)
                        and record.output_dataset_ids.get(name) == identifier}
            members = {name: receipt["members"][name] for name in complete}
            # Upgrade legacy caches without redownloading their canonical plots
            # merely to recover a missing separately published GPX collection.
            if reuse and not receipt and (staging / "results_archive.zip").is_file():
                with zipfile.ZipFile(staging / "results_archive.zip") as archive:
                    paths = [member.filename for member in archive.infolist() if not member.is_dir()]
                if all((staging / path).is_file() for path in paths):
                    complete["results_archive"] = current_manifest.archive_dataset_id
                    members["results_archive"] = ["results_archive.zip", *paths]
            output_ids: dict[str, str] = {}
            usable_downloads = len(complete)
            failures: dict[str, str] = {}
            archive_path: Path | None = None
            archive_extracted = "results_archive" in complete
            suffixes = _RESULT_SUFFIXES
            prefetched = self._prefetch_results({
                name: (record.output_dataset_ids[name], staging / f"{name}{suffix}")
                for name, suffix in suffixes.items() if record.output_dataset_ids.get(name) and name not in complete
            })
            for name, suffix in suffixes.items():
                if name in complete:
                    continue
                target = staging / f"{name}{suffix}"
                dataset_id = record.output_dataset_ids.get(name)
                dataset = None
                if not dataset_id and outputs is not None:
                    try:
                        dataset = outputs.get_dataset(name)
                    except Exception:
                        continue
                try:
                    if dataset_id:
                        if prefetched.get(name) is not None:
                            raise prefetched[name]
                        output_ids[name] = dataset_id
                    elif dataset is not None:
                        dataset.download(str(target))
                        output_ids[name] = str(getattr(dataset, "id", ""))
                    else:
                        continue
                except Exception as exc:
                    target.unlink(missing_ok=True)
                    failures[name] = str(exc)
                    continue
                if name == "results_archive":
                    archive_path = target
                else:
                    usable_downloads += 1
                    complete[name] = output_ids[name]
                    members[name] = [target.relative_to(staging).as_posix()]
            if archive_path is not None:
                try:
                    with measure("archive_extract"):
                        _extract_results_archive(archive_path, staging)
                    usable_downloads += 1
                    archive_extracted = True
                    complete["results_archive"] = output_ids["results_archive"]
                    with zipfile.ZipFile(archive_path) as archive:
                        members["results_archive"] = [archive_path.relative_to(staging).as_posix(), *(
                            member.filename for member in archive.infolist() if not member.is_dir())]
                except Exception as exc:
                    failures["results_archive"] = f"extraction: {exc}"
            # The archive is canonical for plots and diagnostics because it
            # preserves JSON/NPZ pairs. Galaxy's table, CIF, and GPX
            # collections are separate published outputs, so retain them even
            # when an archive was extracted successfully.
            collection_names = (
                ("tables", "phases", "gpx_projects")
                if archive_extracted
                else _RESULT_COLLECTIONS
            )
            prefetched_collections = self._prefetch_results({
                name: (record.output_dataset_ids[name], staging / name)
                for name in collection_names if record.output_dataset_ids.get(name) and name not in complete
            }, collections=True)
            for name in collection_names:
                if name in complete:
                    continue
                collection_id = record.output_dataset_ids.get(name)
                collection = None
                if not collection_id:
                    if outputs is None:
                        continue
                    try:
                        collection = outputs.get_collection(name)
                    except Exception:
                        continue
                target = staging / name
                try:
                    if collection_id:
                        if prefetched_collections.get(name) is not None:
                            raise prefetched_collections[name]
                    else:
                        _download_collection_archive(collection, target)
                except Exception as exc:
                    shutil.rmtree(target, ignore_errors=True)
                    failures[name] = str(exc)
                    if collection is not None and getattr(collection, "id", None):
                        output_ids[name] = str(collection.id)
                    continue
                usable_downloads += 1
                output_ids[name] = collection_id or str(getattr(collection, "id", ""))
                complete[name] = output_ids[name]
                members[name] = [path.relative_to(staging).as_posix() for path in target.rglob("*") if path.is_file()]
            record.output_dataset_ids.update(output_ids)
            if failures and self._has_result_artifacts(destination) and (
                    not reuse or not receipt or not receipt.get("failures")):
                # Never mix a newly downloaded summary with previous fits or
                # projects after an incomplete replacement attempt.
                (destination / _REFRESH_RECEIPT).write_text(json.dumps(dict(
                    attempted_manifest=current_manifest.model_dump(mode="json"), failures=failures)), encoding="utf-8")
                raise RuntimeError("Incomplete result downloads: " + "; ".join(f"{name}: {error}" for name, error in failures.items()))
            if not usable_downloads:
                details = "; ".join(f"{name}: {error}" for name, error in failures.items())
                message = (
                    "Galaxy did not return the declared result outputs"
                    if outputs is None and not record.output_dataset_ids
                    else "Galaxy returned no downloadable RADAR-PD result artifacts"
                )
                raise RuntimeError(f"{message}: {details}" if details else message)
            manifest = current_manifest
            if manifest.archive_dataset_id == "legacy-no-archive" and record.output_dataset_ids.get("results_archive"):
                manifest = manifest.model_copy(update={"archive_dataset_id": record.output_dataset_ids["results_archive"]})
            (staging / ".radar-pd-cache.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
            (staging / _ARTIFACT_RECEIPT).write_text(json.dumps(dict(
                schema="radar-pd-cache-artifacts/v1", complete=complete, members=members, failures=failures)), encoding="utf-8")
            (staging / _REFRESH_RECEIPT).unlink(missing_ok=True)
            self._ensure_plot_observation(record, staging, allow_download=False)
            with measure("cache_publish"):
                with self._lock:
                    _replace_result_directory(staging, destination)
            record.output_dataset_ids.update(output_ids)
            record.output_dir = str(destination)
            record.status = record.analysis_status or RunStatus.OK
            record.analysis_status = record.status
            record.result_status = ResultStatus.STALE if failures else ResultStatus.READY
            record.cache_manifest = manifest
            record.stage = "Results available; downloads incomplete" if failures else "Results ready"
            record.progress = 100
            record.message = (
                "Results available; downloads incomplete for " + ", ".join(sorted(failures)) + ". Reopen results to retry missing outputs."
                if failures
                else ""
            )
        except Exception as exc:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            record.status = record.analysis_status or RunStatus.OK
            retained = self._has_result_artifacts(destination)
            record.result_status = ResultStatus.STALE if retained else ResultStatus.ERROR
            record.stage = "Results retained; refresh incomplete" if retained else "Analysis complete; results unavailable"
            record.progress = 100
            record.message = (f"Result refresh incomplete: {exc}. Showing the previous local cache; current downloads are incomplete."
                              if retained else f"Analysis finished, but result download failed: {exc}")
            if retained:
                record.output_dir = str(destination)
                record.cache_manifest = self._read_cache_manifest(destination)
                if not (destination / _REFRESH_RECEIPT).exists():
                    try:
                        (destination / _REFRESH_RECEIPT).write_text(json.dumps(dict(
                            attempted_manifest=current_manifest.model_dump(mode="json") if current_manifest else None,
                            failures={"refresh": str(exc)})), encoding="utf-8")
                    except OSError:
                        pass
        record.updated_utc = datetime.now(timezone.utc).isoformat()
        return record

    def _ensure_plot_observation(self, record: RunRecord, root: Path, *, allow_download: bool = True) -> None:
        with measure("observation_check"):
            self._bind_plot_observation(
                record, root, fetch=self.cache_pattern_observation if allow_download else None)

    @staticmethod
    def _bind_plot_observation(record: RunRecord, root: Path, *, fetch: Callable | None = None) -> None:
        """Bind optional display masks to this job without re-running analysis.

        New collections prefetch the direct observation with their other small
        outputs. Reopening an older cache may fetch just its immutable receipt.
        Failure is a display limitation, never a scientific-job failure.
        """
        from .scan_interpretation import MAX_BYTES, Pattern, load_pattern

        binding = {"schema": "radar-pd-plot-observation-binding/v1",
                   "job_id": str(record.galaxy_job_id or record.uid), "status": "unavailable"}
        previous = {}
        try:
            previous = json.loads((root / "plot_observation_binding.json").read_text(encoding="utf-8"))
            if not isinstance(previous, dict):
                previous = {}
        except (OSError, ValueError):
            pass
        try:
            summary_path = next((p for p in (root / "summary.json", root / "ndip" / "summary.json") if p.is_file()), None)
            if summary_path is None or summary_path.stat().st_size > MAX_BYTES:
                raise ValueError("Result receipt unavailable")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if not isinstance(summary, dict):
                raise ValueError("Result receipt is not an object")
            descriptor = dict(summary.get("pattern_observation") or {})
            source = (summary.get("provenance") or {}).get("input") or {}
            source_hash = source.get("original_product_sha256") or source.get("source_sha256")
            if not re.fullmatch(r"[0-9a-f]{64}", str(source_hash or "")):
                raise ValueError("Observation source identity unavailable")
            project_hash = str(descriptor.get("source_gpx_sha256") or "")
            if (not re.fullmatch(r"[0-9a-f]{64}", project_hash)
                    or project_hash != (summary.get("observables") or {}).get("source_gpx_sha256")):
                raise ValueError("Result and observation project identities differ")
            checksum = str(descriptor.get("sha256") or "")
            if not re.fullmatch(r"[0-9a-f]{64}", checksum):
                raise ValueError("Observation checksum unavailable")

            def verified(path: Path) -> dict:
                packet = load_pattern(path, expected_sha256=checksum)
                Pattern.parse(packet)
                if packet.get("source_gpx_sha256") != descriptor.get("source_gpx_sha256"):
                    raise ValueError("Observation project identity differs")
                if (packet.get("context") or {}).get("source_product_sha256") != source_hash:
                    raise ValueError("Observation source identity differs")
                return packet

            selected = None
            candidates = [root / "pattern_observation.json", root / "tables" / "Pattern_observation.json"]
            tables = root / "tables"
            if tables.is_dir():
                candidates.extend(tables.glob("*Pattern_observation.json"))
            for candidate in dict.fromkeys(candidates):
                if not candidate.is_file():
                    continue
                try:
                    verified(candidate)
                    selected = candidate
                    break
                except (OSError, ValueError, TypeError):
                    continue
            dataset_id = record.output_dataset_ids.get("pattern_observation")
            identity = {"job_id": binding["job_id"], "sha256": checksum,
                        "source_gpx_sha256": project_hash, "source_product_sha256": source_hash,
                        "dataset_id": dataset_id, "collection_id": record.output_dataset_ids.get("tables")}
            if (selected is None and previous.get("download_attempted")
                    and previous.get("fetch_identity") == identity):
                # Local navigation must not erase the bounded failed-fetch
                # memory and make the next ordinary open retry implicitly.
                binding.update(fetch_identity=identity, download_attempted=True)
            if selected is None and fetch is not None:
                binding.update(fetch_identity=identity, download_attempted=True)
                if previous.get("download_attempted") and previous.get("fetch_identity") == identity:
                    raise ValueError("Observation fetch already attempted; refresh results to retry")
                receipt = {**descriptor, **({"dataset_id": dataset_id} if dataset_id else {})}
                cached = fetch(receipt, collection_id=record.output_dataset_ids.get("tables"))
                cached_path = Path(cached["local_path"])
                verified(cached_path)
                selected = root / "pattern_observation.json"
                with tempfile.NamedTemporaryFile(dir=root, suffix=".partial", delete=False) as handle:
                    temporary = Path(handle.name)
                    handle.write(cached_path.read_bytes())
                try:
                    temporary.replace(selected)
                finally:
                    temporary.unlink(missing_ok=True)
            if selected is None:
                raise ValueError("Observation validity metadata unavailable")
            binding.update(status="verified", pattern_path=selected.relative_to(root).as_posix(),
                           sha256=checksum, source_gpx_sha256=descriptor["source_gpx_sha256"],
                           source_product_sha256=source_hash)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, requests.RequestException):
            binding["notice"] = "Observation validity metadata could not be verified; difference is withheld."
        try:
            (root / "plot_observation_binding.json").write_text(json.dumps(binding, sort_keys=True), encoding="utf-8")
        except OSError:
            pass

    def result_payload(self, record: RunRecord) -> dict[str, Any]:
        root = record.local_output_dir
        if root is None:
            return {}
        self._ensure_plot_observation(record, root)
        return self._cached_result_files(root)

    @staticmethod
    def cached_result_payload(record: RunRecord) -> dict[str, Any]:
        """Read only this local cache, including fail-closed mask validation."""
        root = record.local_output_dir
        if root is None:
            return {}
        GalaxyService._bind_plot_observation(record, root)
        return GalaxyService._cached_result_files(root)

    @staticmethod
    def _cached_result_files(root: Path) -> dict[str, Any]:
        payload: dict[str, Any] = {"artifacts": []}
        for key in ("summary", "state", "gpx_index", "input_manifest"):
            candidates = (root / f"{key}.json", root / "ndip" / f"{key}.json")
            path = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
            if path.is_file():
                try:
                    payload[key] = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    payload[key] = {}
        for path in sorted(root.rglob("*")):
            if path.is_file():
                payload["artifacts"].append(
                    {
                        "name": path.name,
                        "kind": path.parent.name if path.parent != root else "result",
                        "path": str(path),
                        "size": path.stat().st_size,
                    }
                )
        return payload

    def monitor(
        self,
        record: RunRecord,
        callback: Callable[[RunRecord], None],
        *,
        poll_seconds: float = 5.0,
    ) -> None:
        """Blocking monitor intended for a background thread."""

        import time

        while record.status not in {RunStatus.OK, RunStatus.ERROR, RunStatus.CANCELLED}:
            try:
                record = self.refresh(record)
            except Exception as exc:
                record.message = str(exc)
            callback(record)
            if record.status in {RunStatus.OK, RunStatus.ERROR, RunStatus.CANCELLED}:
                break
            time.sleep(poll_seconds)
        if record.status == RunStatus.OK:
            try:
                record = self.collect_results(record)
            except Exception as exc:
                record.status = RunStatus.ERROR
                record.stage = "Result download failed"
                record.progress = 100
                record.message = f"Analysis finished, but result download failed: {exc}"
            callback(record)
