"""Stable browser-upload controls for scientific input files.

The NOVA ``FileUpload`` component wraps its button in a parent-activated menu
and creates a second server-file input. In conditionally displayed forms that
menu can be re-attached by Vue, duplicating the control and causing sibling
upload models to be replaced. RADAR-PD uses explicit Galaxy History and SNS
sources, so this component only handles direct browser uploads.
"""

from __future__ import annotations

import itertools
import hashlib
import re
import shlex
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Iterable

from trame.app import get_server
from trame.widgets import html, vuetify3 as vuetify


_UPLOAD_IDS = itertools.count(1)
_BROWSER_UPLOADS: dict[Path, str] = {}
_MAX_CIF_BYTES = 20 * 1024 * 1024
_MAX_ARCHIVE_BYTES = 500 * 1024 * 1024
_MAX_ARCHIVE_CIFS = 5000
_MAX_ARCHIVE_UNCOMPRESSED_BYTES = 2 * 1024 * 1024 * 1024
_FORMULA_TOKEN = r"[A-Z][a-z]?(?:\d+(?:\.\d*)?|\.\d+)?"

_ELEMENT_SYMBOLS = set("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og D T".split())


def cif_element_suggestion(text: str, *, require_atom_types: bool = False) -> list[str]:
    """Suggest CIF chemistry without guessing from filenames or sample titles.

    Explicit atom-type loops and declared formulae are the evidence. This is a
    setup aid; CIF interpretation and phase generation remain with GSAS-II.
    Unreadable/unknown atom types make the loop unavailable rather than silently
    producing an incomplete element filter.

    ``require_atom_types`` is the stricter archive-preview mode: atom-site
    loops must declare readable types. Standalone type tables and formulae
    cannot prove which species actually occupy the sites.
    """
    found: set[str] = set()
    atom_elements: set[str] = set()
    for match in re.finditer(r"(?im)^\s*_chemical_formula_(?:sum|structural)\s+([^\r\n]+)", text):
        try:
            formula = shlex.split(match[1], comments=True)[0]
        except (ValueError, IndexError):
            continue
        symbols = re.findall(r"[A-Z][a-z]?", formula)
        remainder = re.sub(r"[A-Z][a-z]?", "", formula)
        if symbols and all(s in _ELEMENT_SYMBOLS for s in symbols) and not re.search(r"[^\d\s.()+\-\[\],/]", remainder):
            found.update(symbols)
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        if lines[index].strip().lower() != "loop_":
            index += 1
            continue
        index += 1
        headers = []
        while index < len(lines):
            line = lines[index].strip()
            if not line or line.startswith("#"):
                index += 1
                continue
            if not line.startswith("_"):
                break
            headers.append(line.split()[0].lower())
            index += 1
        if (require_atom_types and "_atom_site_type_symbol" not in headers
                and any(h == "_atom_site_label" or h.startswith(("_atom_site_fract_", "_atom_site_cartn_"))
                        for h in headers)):
            raise ValueError("A CIF atom-site loop has no explicit atom types")
        type_headers = ("_atom_site_type_symbol",) if require_atom_types else ("_atom_site_type_symbol", "_atom_type_symbol")
        target = next((headers.index(h) for h in type_headers if h in headers), None)
        if target is None:
            continue
        values = []
        while index < len(lines):
            line = lines[index].strip()
            if line.lower().startswith(("loop_", "data_", "stop_", "save_")) or line.startswith("_"):
                break
            index += 1
            if not line or line.startswith("#"):
                continue
            try:
                values.extend(shlex.split(line, comments=True))
            except ValueError:
                values = []
                break
        if not headers or not values or len(values) % len(headers):
            if require_atom_types:
                raise ValueError("A CIF atom-type loop is incomplete or unreadable")
            continue
        symbols = set()
        for value in values[target::len(headers)]:
            # CIF atom types use both Fe3+ and Fe+3 (the latter occurs in
            # COD source CIFs). This only selects the chemical symbol; no
            # charge or isotope label is changed in the underlying source.
            pattern = (r"([A-Z][a-z]?)(?:(?:\d+(?:\.\d+)?)?[+\-]|[+\-]\d+(?:\.\d+)?|\d+)?"
                       if require_atom_types else r"([A-Z][a-z]?)(?:\d*(?:[+\-])?)?")
            match = re.fullmatch(pattern, value)
            if match is None or match[1] not in _ELEMENT_SYMBOLS:
                if require_atom_types:
                    raise ValueError("A CIF atom type is unavailable or unsupported")
                symbols = set()
                break
            symbols.add(match[1])
        atom_elements.update(symbols)
        found.update(symbols)
    if require_atom_types:
        if not atom_elements:
            raise ValueError("The CIF has no readable atom-type loop")
        # Archive suggestions must cover the actual mapped source atoms. A
        # formula/name elsewhere in the file cannot repair a corrupt loop.
        return sorted(atom_elements)
    return sorted(found)


def safe_client_filename(value: Any) -> str:
    """Reduce a browser-provided filename to one safe local path component."""

    candidate = str(value or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
    candidate = candidate.replace("\x00", "")
    candidate = re.sub(r"[^\w.() +\-]", "_", candidate, flags=re.UNICODE)
    candidate = candidate.strip(". ")
    return candidate if candidate and candidate not in {".", ".."} else "upload"


def store_browser_upload(contents: bytes, original_name: Any) -> Path:
    """Persist an uploaded blob under its sanitized original basename."""

    directory = Path(tempfile.mkdtemp(prefix="radar_pd_upload_"))
    target = directory / safe_client_filename(original_name)
    target.write_bytes(contents)
    _BROWSER_UPLOADS[target.resolve()] = hashlib.sha256(contents).hexdigest()
    return target


def read_browser_upload(path: str, *, max_bytes: int, suffix: str) -> bytes:
    """Read only a blob uploaded in this server session, unchanged since upload.

    Browser state is editable by its client; a submitted path is not authority
    to read arbitrary files from the NOVA container.
    """
    target = Path(path)
    resolved = target.resolve()
    expected = _BROWSER_UPLOADS.get(resolved)
    if target.is_symlink() or expected is None or target.suffix.lower() != suffix:
        raise ValueError('Upload the requested file in this session first.')
    with target.open('rb') as handle:
        contents = handle.read(max_bytes + 1)
    if len(contents) > max_bytes:
        raise ValueError('The uploaded file exceeds the allowed size.')
    if hashlib.sha256(contents).hexdigest() != expected:
        raise ValueError('The uploaded file changed; upload it again.')
    return contents


def _scientific_cif_display_name(name: str, formula: str, declared_name: str) -> str:
    """Mirror the database builder's scientific-name fallback in upload previews."""

    reduced_formula = re.sub(r"\s+", "", str(formula or "").strip())
    formula_tokens = re.findall(_FORMULA_TOKEN, reduced_formula)
    if formula_tokens and "".join(formula_tokens) == reduced_formula:
        reduced_formula = re.sub(
            r"([A-Z][a-z]?)1(?:\.0+)?(?=[A-Z]|$)",
            r"\1",
            reduced_formula,
        )
    phase_name = str(declared_name or "").strip()
    if reduced_formula and phase_name:
        formula_key = re.sub(r"[^a-z0-9]+", "", reduced_formula.casefold())
        name_key = re.sub(r"[^a-z0-9]+", "", phase_name.casefold())
        if formula_key == name_key:
            return reduced_formula
        if formula_key and formula_key in name_key:
            return phase_name
        return f"{reduced_formula} - {phase_name}"
    if reduced_formula:
        return reduced_formula
    if phase_name:
        return phase_name
    filename_label = re.sub(r"[_-]+", " ", Path(name).stem).strip()
    return filename_label or "Unknown phase"


def inspect_cif_upload(contents: bytes, original_name: Any) -> dict[str, Any]:
    """Validate one browser CIF before it is uploaded to Galaxy.

    This is intentionally a fast structural preflight rather than a diffraction
    simulation. The database builder remains the scientific authority, but an
    empty, mislabeled, duplicated, or obviously incomplete file should be
    rejected while the user can still correct the selection.
    """

    name = safe_client_filename(original_name)
    if Path(name).suffix.lower() != ".cif":
        raise ValueError(f"{name}: expected a .cif file")
    if not contents:
        raise ValueError(f"{name}: file is empty")
    if len(contents) > _MAX_CIF_BYTES:
        raise ValueError(f"{name}: file exceeds the 20 MB CIF limit")
    text = contents.decode("utf-8-sig", errors="replace")
    lowered = text.lower()
    if not re.search(r"(?m)^\s*data_\S*", text, flags=re.IGNORECASE):
        raise ValueError(f"{name}: no CIF data block was found")
    required_cell_tags = (
        "_cell_length_a",
        "_cell_length_b",
        "_cell_length_c",
        "_cell_angle_alpha",
        "_cell_angle_beta",
        "_cell_angle_gamma",
    )
    missing = [tag for tag in required_cell_tags if tag not in lowered]
    if missing:
        raise ValueError(f"{name}: missing unit-cell fields ({', '.join(missing)})")

    def _tag_value(*tags: str) -> str:
        for tag in tags:
            match = re.search(
                rf"(?im)^\s*{re.escape(tag)}\s+(?:'([^']+)'|\"([^\"]+)\"|(\S+))",
                text,
            )
            if match:
                return next((value for value in match.groups() if value), "")
        return ""

    formula = _tag_value("_chemical_formula_sum", "_chemical_formula_structural")
    declared_name = _tag_value(
        "_pd_phase_name",
        "_chemical_name_common",
        "_chemical_name_mineral",
        "_chemical_name_systematic",
    )
    if declared_name.casefold() in {"#(c)", "global", "none", "unknown", "vesta_phase_1", "?", "."}:
        declared_name = ""
    display_name = _scientific_cif_display_name(name, formula, declared_name)
    if formula:
        display_name_source = "formula"
    elif declared_name:
        display_name_source = "declared_name"
    else:
        display_name_source = "filename"

    return {
        "name": name,
        "size": len(contents),
        "digest": hashlib.sha256(contents).hexdigest(),
        "formula": formula,
        "phase_name": declared_name,
        "display_name": display_name,
        "display_name_source": display_name_source,
        "space_group": _tag_value("_space_group_it_number", "_symmetry_int_tables_number"),
        "elements": cif_element_suggestion(text),
    }


def inspect_cif_archive(contents: bytes, original_name: Any) -> dict[str, Any]:
    """Validate a ZIP as a bounded collection of CIF structures."""

    name = safe_client_filename(original_name)
    if Path(name).suffix.lower() != ".zip":
        raise ValueError(f"{name}: expected a .zip archive")
    if not contents:
        raise ValueError(f"{name}: archive is empty")
    if len(contents) > _MAX_ARCHIVE_BYTES:
        raise ValueError(f"{name}: archive exceeds the 500 MB upload limit")

    archive_path = store_browser_upload(contents, name)
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = [item for item in archive.infolist() if not item.is_dir() and item.filename.lower().endswith(".cif")]
            if not members:
                raise ValueError(f"{name}: no CIF files were found")
            if len(members) > _MAX_ARCHIVE_CIFS:
                raise ValueError(f"{name}: contains more than {_MAX_ARCHIVE_CIFS:,} CIF files")
            total_size = sum(max(0, item.file_size) for item in members)
            if total_size > _MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                raise ValueError(f"{name}: uncompressed CIF content exceeds 2 GB")

            rejected = 0
            digests: set[str] = set()
            for member in members:
                if member.file_size > _MAX_CIF_BYTES:
                    rejected += 1
                    continue
                try:
                    metadata = inspect_cif_upload(archive.read(member), Path(member.filename).name)
                    digests.add(str(metadata["digest"]))
                except Exception:
                    rejected += 1
    except zipfile.BadZipFile as exc:
        archive_path.unlink(missing_ok=True)
        raise ValueError(f"{name}: invalid ZIP archive") from exc
    except Exception:
        archive_path.unlink(missing_ok=True)
        raise

    return {
        "name": name,
        "size": len(contents),
        "digest": hashlib.sha256(contents).hexdigest(),
        "path": str(archive_path),
        "source_type": "ZIP archive",
        "cif_count": len(digests),
        "rejected_count": rejected,
        "status": "Ready" if digests else "Rejected",
        "detail": f"{len(digests):,} usable CIF(s)" + (f" / {rejected:,} skipped" if rejected else ""),
    }


class CifSourceArchiveError(ValueError):
    """No source survived validation; preserve the producer's per-file reasons."""

    def __init__(self, failures: list[str]):
        super().__init__('No usable CIF structures remained after validation')
        self.failures = list(failures)


def build_cif_source_archive(source_paths: Iterable[str], library_name: str) -> tuple[Path, dict[str, Any]]:
    """Create one validated, deduplicated CIF bundle from CIF and ZIP sources."""

    directory = Path(tempfile.mkdtemp(prefix="radar_pd_cif_bundle_"))
    safe_name = safe_client_filename(library_name or "custom_library").rsplit(".", 1)[0] or "custom_library"
    target = directory / f"{safe_name}_cif_sources.zip"
    seen: set[str] = set()
    skipped: list[str] = []
    written = 0
    elements: set[str] = set()
    unknown_elements = 0

    def add_cif(output: zipfile.ZipFile, contents: bytes, original_name: str) -> None:
        nonlocal written, unknown_elements
        try:
            metadata = inspect_cif_upload(contents, original_name)
        except Exception as exc:
            skipped.append(str(exc))
            return
        digest = str(metadata["digest"])
        if digest in seen:
            skipped.append(f"{metadata['name']}: duplicate structure file")
            return
        seen.add(digest)
        elements.update(metadata["elements"])
        if not metadata["elements"]:
            unknown_elements += 1
        written += 1
        output.writestr(f"cifs/{written:05d}_{safe_client_filename(metadata['name'])}", contents)

    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as output:
        for raw_path in source_paths:
            source = Path(str(raw_path))
            if not source.is_file():
                skipped.append(f"{source.name or source}: source is unavailable")
                continue
            if source.suffix.lower() == ".cif":
                add_cif(output, source.read_bytes(), source.name)
                continue
            if source.suffix.lower() != ".zip":
                skipped.append(f"{source.name}: expected CIF or ZIP")
                continue
            try:
                with zipfile.ZipFile(source) as archive:
                    members = [item for item in archive.infolist() if not item.is_dir() and item.filename.lower().endswith(".cif")]
                    if not members:
                        skipped.append(f"{source.name}: contains no CIF files")
                    for member in members[_MAX_ARCHIVE_CIFS:]:
                        skipped.append(f"{Path(member.filename).name}: exceeds the {_MAX_ARCHIVE_CIFS:,} CIF archive limit")
                    for member in members[:_MAX_ARCHIVE_CIFS]:
                        if member.file_size > _MAX_CIF_BYTES:
                            skipped.append(f"{Path(member.filename).name}: exceeds the 20 MB CIF limit")
                            continue
                        add_cif(output, archive.read(member), Path(member.filename).name)
            except zipfile.BadZipFile:
                skipped.append(f"{source.name}: invalid ZIP archive")

    if not written:
        target.unlink(missing_ok=True)
        raise CifSourceArchiveError(skipped)
    duplicate_count = sum(reason.endswith(": duplicate structure file") for reason in skipped)
    return target, {"cif_count": written, "source_count": written + len(skipped),
                    "skipped_count": len(skipped), "failures": skipped,
                    "duplicate_count": duplicate_count,
                    "elements": sorted(elements), "unknown_elements": unknown_elements}


def display_filename(value: Any) -> str:
    """Return only the basename of a local, browser, or Windows-style path."""

    text = str(value or "").replace("\\", "/")
    return text.rsplit("/", 1)[-1] if text else ""


def browser_named_file_js(
    trigger_name: str, *, start_trigger: str | None = None, source_type: str = ""
) -> str:
    """Return the Trame-supported bridge for one browser ``File`` object."""

    # Event expressions are embedded in a double-quoted Vue attribute. Keep
    # the label a single-quoted JS literal as well as preserving its contents.
    kind = source_type.replace('\\', '\\\\').replace("'", "\\'").replace('"', '\\x22').replace('\n', '\\n').replace('\r', '\\r')
    started = (
        f"trigger('{start_trigger}', [file.name, '{kind}']); "
        if start_trigger else ""
    )
    return (
        "($event) => { const value=$event; const selected=Array.isArray(value) ? value : (value ? [value] : []); "
        "const file=selected[0]; if (!file) return; "
        + started
        + "return file.arrayBuffer().then((contents) => {"
        f" return trigger('{trigger_name}', [contents, file.name]);"
        "}); }"
    )


class NamedFileUpload:
    """Render one direct, stable local-file upload card.

    ``v_model`` is the persisted server-side path consumed by RADAR-PD. A
    private client model holds the browser ``File`` object, so choosing this
    file cannot overwrite a sibling upload. The browser input is mounted once
    and is never recreated when surrounding setup sections are collapsed.
    """

    def __init__(
        self,
        v_model: str,
        *,
        label: str,
        extensions: Iterable[str] | None = None,
        help_text: str = "",
        optional: bool = False,
        return_contents: bool = False,
        show_server_files: bool = False,
        color: str = "#15543c",
        key: str | None = None,
        max_bytes: int | None = None,
        **_: Any,
    ) -> None:
        if return_contents:
            raise ValueError("NamedFileUpload stores a path; return_contents=True is unsupported")
        # Kept in the signature for source compatibility. Pod filesystem
        # browsing is deliberately not a user-facing data source.
        del show_server_files

        self.server = get_server(None, client_type="vue3")
        self.v_model = v_model
        self.extensions = list(extensions or [])
        self.instance_id = next(_UPLOAD_IDS)
        self.key = key or f"radar-upload-{self.instance_id}"
        key_slug = self.key.replace("-", "_")
        self.client_model = f"{key_slug}_browser_file"
        self.display_model = f"{key_slug}_display_name"
        self.ref_name = f"{key_slug}_input"
        self.decode_trigger = f"decode_named_blob_{self.instance_id}"
        self.clear_trigger = f"clear_named_blob_{self.instance_id}"
        self.current_path: Path | None = None
        self.error_model = f"{key_slug}_upload_error"

        state = self.server.state
        setattr(state, self.client_model, None)
        setattr(state, self.display_model, display_filename(getattr(state, v_model, "")))
        setattr(state, self.error_model, "")

        @self.server.controller.trigger(self.decode_trigger)
        def _decode_named_blob(contents: bytes, original_name: str = "upload") -> None:
            if max_bytes is not None and len(contents) > max_bytes:
                # A rejected replacement must not leave the previous file active.
                self.current_path = None
                setattr(state, self.v_model, "")
                setattr(state, self.display_model, "")
                setattr(state, self.error_model, f"File exceeds the {max_bytes // (1024*1024)} MiB upload limit")
                setattr(state, self.client_model, None)
                state.flush()
                return
            target = store_browser_upload(contents, original_name)
            self.current_path = target
            setattr(state, self.error_model, "")
            setattr(state, self.v_model, str(target))
            setattr(state, self.display_model, target.name)
            setattr(state, self.client_model, None)
            state.flush()

        @self.server.controller.trigger(self.clear_trigger)
        def _clear_named_blob() -> None:
            self.current_path = None
            setattr(state, self.error_model, "")
            setattr(state, self.v_model, "")
            setattr(state, self.display_model, "")
            setattr(state, self.client_model, None)
            state.flush()

        @state.change(v_model)
        def _sync_display_name(**kwargs: Any) -> None:
            value = kwargs.get(v_model, getattr(state, v_model, ""))
            setattr(state, self.display_model, display_filename(value))

        accepted = ",".join(self.extensions)
        # Vuetify may emit File or File[]. The event is authoritative: its
        # v-model can still hold the previous selection when this runs.
        decode_js = browser_named_file_js(self.decode_trigger)
        empty_label = "Optional" if optional else "No file selected"

        # Trame treats ``key`` as a JavaScript expression. Quote constant keys
        # so Vue receives stable string identities instead of unresolved names.
        with html.Div(classes="radar-upload-card", key=repr(self.key)):
            vuetify.VAlert(v_if=self.error_model, text=(self.error_model,), type="error", density="compact", variant="tonal")
            vuetify.VFileInput(
                v_model=(self.client_model,),
                __properties=["accept"],
                accept=accepted,
                classes="radar-hidden-file-input",
                ref=self.ref_name,
                key=repr(f"{self.key}-native"),
                update_modelValue=decode_js,
            )
            with html.Div(classes="radar-upload-copy"):
                html.Div(label, classes="radar-upload-label")
                html.Div(help_text or f"Accepted: {accepted}", classes="radar-upload-help")
                html.Div(
                    f"{{{{ {self.display_model} || '{empty_label}' }}}}",
                    classes=(
                        f"{self.display_model} ? 'radar-upload-filename is-ready' : 'radar-upload-filename'",
                    ),
                )
            with html.Div(classes="radar-upload-actions"):
                vuetify.VBtn(
                    text=(f"{self.display_model} ? 'Replace' : 'Choose file'",),
                    size="small",
                    variant="outlined",
                    color=color,
                    prepend_icon="mdi-upload-outline",
                    click=f"trame.refs.{self.ref_name}.click()",
                    key=repr(f"{self.key}-choose"),
                )
                vuetify.VBtn(
                    icon="mdi-close",
                    title="Clear selected file",
                    size="x-small",
                    variant="text",
                    color="#7c2d2d",
                    v_show=f"!!{self.display_model}",
                    click=f"trigger('{self.clear_trigger}')",
                    key=repr(f"{self.key}-clear"),
                )


class NamedMultiCifUpload:
    """Collect any number of validated CIF or ZIP sources, one at a time.

    Trame's Vuetify bridge reliably transfers one browser ``File`` per event.
    Repeated additions provide the same multi-source result without depending
    on an unsupported native ``change`` event or fragile multi-file payload.
    """

    def __init__(
        self,
        v_model: str,
        rows_model: str,
        *,
        key: str = "radar-cif-library-upload",
        color: str = "#15543c",
    ) -> None:
        self.server = get_server(None, client_type="vue3")
        self.v_model = v_model
        self.rows_model = rows_model
        self.key = key
        key_slug = key.replace("-", "_")
        self.ref_name = f"{key_slug}_input"
        self.archive_ref_name = f"{key_slug}_archive_input"
        self.client_model = f"{key_slug}_browser_file"
        self.archive_client_model = f"{key_slug}_browser_archive"
        self.decode_trigger = f"decode_{key_slug}"
        self.decode_archive_trigger = f"decode_archive_{key_slug}"
        self.upload_start_trigger = f"start_upload_{key_slug}"
        self.remove_trigger = f"remove_{key_slug}"
        self.clear_trigger = f"clear_{key_slug}"
        self.upload_message_model = f"{key_slug}_upload_message"

        state = self.server.state
        if getattr(state, v_model, None) is None:
            setattr(state, v_model, [])
        if getattr(state, rows_model, None) is None:
            setattr(state, rows_model, [])
        setattr(state, self.client_model, None)
        setattr(state, self.archive_client_model, None)
        setattr(state, self.upload_message_model, "")

        @self.server.controller.trigger(self.upload_start_trigger)
        def _mark_upload_started(original_name: str = "upload", source_type: str = "CIF") -> None:
            setattr(
                state,
                self.upload_message_model,
                f"Reading {safe_client_filename(original_name)} ({source_type})...",
            )
            state.flush()

        @self.server.controller.trigger(self.decode_trigger)
        def _decode_cif(contents: bytes, original_name: str = "upload.cif") -> None:
            rows = list(getattr(state, self.rows_model, []) or [])
            paths = list(getattr(state, self.v_model, []) or [])
            try:
                metadata = inspect_cif_upload(contents, original_name)
                duplicate = next((row for row in rows if row.get("digest") == metadata["digest"]), None)
                if duplicate:
                    raise ValueError(f"{metadata['name']}: duplicates {duplicate.get('name', 'an existing selection')}")
                target = store_browser_upload(contents, metadata["name"])
                metadata.update(
                    {
                        "path": str(target),
                        "source_type": "Loose CIF",
                        "cif_count": 1,
                        "rejected_count": 0,
                        "status": "Ready",
                        "detail": " / ".join(
                            value
                            for value in (
                                metadata.get("display_name") or "Unknown phase",
                                (
                                    "formula will be derived from atomic sites during build"
                                    if metadata.get("display_name_source") == "filename"
                                    else ""
                                ),
                                f"SG {metadata['space_group']}" if metadata.get("space_group") else "",
                            )
                            if value
                        )
                        or "CIF structure preflight passed",
                    }
                )
                paths.append(str(target))
            except Exception as exc:
                metadata = {
                    "name": safe_client_filename(original_name),
                    "path": "",
                    "digest": "",
                    "source_type": "Loose CIF",
                    "cif_count": 0,
                    "rejected_count": 1,
                    "status": "Rejected",
                    "detail": str(exc),
                }
            rows.append(metadata)
            setattr(state, self.v_model, paths)
            setattr(state, self.rows_model, rows)
            setattr(state, self.client_model, None)
            setattr(state, self.upload_message_model, "")
            state.flush()

        @self.server.controller.trigger(self.decode_archive_trigger)
        def _decode_archive(contents: bytes, original_name: str = "archive.zip") -> None:
            rows = list(getattr(state, self.rows_model, []) or [])
            paths = list(getattr(state, self.v_model, []) or [])
            try:
                metadata = inspect_cif_archive(contents, original_name)
                duplicate = next((row for row in rows if row.get("digest") == metadata["digest"]), None)
                if duplicate:
                    Path(str(metadata.get("path") or "")).unlink(missing_ok=True)
                    raise ValueError(
                        f"{metadata['name']}: duplicates {duplicate.get('name', 'an existing selection')}"
                    )
                paths.append(str(metadata["path"]))
            except Exception as exc:
                metadata = {
                    "name": safe_client_filename(original_name),
                    "path": "",
                    "digest": "",
                    "source_type": "ZIP archive",
                    "cif_count": 0,
                    "rejected_count": 0,
                    "status": "Rejected",
                    "detail": str(exc),
                }
            rows.append(metadata)
            setattr(state, self.v_model, paths)
            setattr(state, self.rows_model, rows)
            setattr(state, self.archive_client_model, None)
            setattr(state, self.upload_message_model, "")
            state.flush()

        @self.server.controller.trigger(self.remove_trigger)
        def _remove_cif(path: str = "", name: str = "") -> None:
            rows = list(getattr(state, self.rows_model, []) or [])
            paths = list(getattr(state, self.v_model, []) or [])
            setattr(
                state,
                self.rows_model,
                [row for row in rows if not (str(row.get("path") or "") == str(path) and str(row.get("name") or "") == str(name))],
            )
            setattr(state, self.v_model, [item for item in paths if str(item) != str(path)])
            setattr(state, self.client_model, None)
            setattr(state, self.archive_client_model, None)
            setattr(state, self.upload_message_model, "")
            state.flush()

        @self.server.controller.trigger(self.clear_trigger)
        def _clear_cifs() -> None:
            setattr(state, self.v_model, [])
            setattr(state, self.rows_model, [])
            setattr(state, self.client_model, None)
            setattr(state, self.archive_client_model, None)
            setattr(state, self.upload_message_model, "")
            state.flush()

        decode_js = browser_named_file_js(
            self.decode_trigger, start_trigger=self.upload_start_trigger, source_type="CIF file"
        )
        decode_archive_js = browser_named_file_js(
            self.decode_archive_trigger, start_trigger=self.upload_start_trigger, source_type="ZIP archive"
        )
        with html.Div(classes="radar-multi-upload", key=repr(key)):
            vuetify.VFileInput(
                v_model=(self.client_model,),
                __properties=["accept"],
                accept=".cif,chemical/x-cif",
                classes="radar-hidden-file-input",
                ref=self.ref_name,
                key=repr(f"{key}-native"),
                update_modelValue=decode_js,
            )
            vuetify.VFileInput(
                v_model=(self.archive_client_model,),
                __properties=["accept"],
                accept=".zip,application/zip",
                classes="radar-hidden-file-input",
                ref=self.archive_ref_name,
                key=repr(f"{key}-archive-native"),
                update_modelValue=decode_archive_js,
            )
            with html.Div(classes="radar-library-source-grid"):
                with html.Div(classes="radar-library-source-card"):
                    html.Strong("Loose CIF files")
                    html.Span("Add one CIF file at a time; repeat to include more.")
                    vuetify.VBtn(
                        "Choose a CIF file",
                        size="small",
                        variant="outlined",
                        color=color,
                        prepend_icon="mdi-file-plus-outline",
                        click=f"trame.refs.{self.ref_name}.click()",
                        classes="radar-library-source-action",
                    )
                with html.Div(classes="radar-library-source-card"):
                    html.Strong("ZIP archives of CIFs")
                    html.Span("Add one ZIP at a time; repeat for more archives. Recommended for large collections.")
                    vuetify.VBtn(
                        "Choose a ZIP archive",
                        size="small",
                        variant="outlined",
                        color=color,
                        prepend_icon="mdi-folder-zip-outline",
                        click=f"trame.refs.{self.archive_ref_name}.click()",
                        classes="radar-library-source-action",
                    )
            html.P(
                "Both choices are equivalent inputs. Every selected source is validated before Build becomes available.",
                classes="radar-field-note radar-library-source-note",
            )
            html.Div(
                f"{{{{ {self.upload_message_model} }}}}",
                v_show=f"!!{self.upload_message_model}",
                classes="radar-library-upload-pending",
            )
            with html.Div(classes="radar-library-source-summary", v_show=f"{self.rows_model}.length > 0"):
                html.Strong(
                    f"{{{{ {self.rows_model}.filter(item => item.status === 'Ready').reduce((sum,item) => sum + (item.cif_count || 0), 0) }}}} usable CIF structure(s)"
                )
                html.Span(
                    f"{{{{ {self.rows_model}.filter(item => item.status === 'Ready').length }}}} selected source(s); duplicates are removed before transfer."
                )
                vuetify.VBtn(
                    "Clear all",
                    size="small",
                    variant="text",
                    color="#7c2d2d",
                    click=f"trigger('{self.clear_trigger}')",
                )
            with vuetify.VExpansionPanels(variant="accordion", v_show=f"{self.rows_model}.length > 0", classes="radar-source-review"):
                with vuetify.VExpansionPanel(title=(f"'Review selected sources (' + {self.rows_model}.length + ')'",)):
                    with vuetify.VExpansionPanelText():
                        with html.Div(v_for=f"item in {self.rows_model}.slice(0, 12)", key="item.name + item.digest", classes="radar-cif-file-row"):
                            with html.Div(classes="radar-file-copy"):
                                html.Strong("{{ item.name }}")
                                html.Span("{{ item.source_type }} / {{ item.status }} / {{ item.detail }}")
                            vuetify.VBtn(
                                icon="mdi-close",
                                title="Remove source",
                                size="x-small",
                                variant="text",
                                color="#7c2d2d",
                                click=f"trigger('{self.remove_trigger}', [item.path, item.name])",
                            )
                        html.P(
                            f"{{{{ {self.rows_model}.length > 12 ? '+' + ({self.rows_model}.length - 12) + ' more sources selected' : '' }}}}",
                            v_show=f"{self.rows_model}.length > 12",
                            classes="radar-field-note",
                        )


__all__ = [
    "NamedFileUpload",
    "NamedMultiCifUpload",
    "browser_named_file_js",
    "display_filename",
    "build_cif_source_archive",
    "inspect_cif_archive",
    "inspect_cif_upload",
    "safe_client_filename",
    "store_browser_upload",
]
