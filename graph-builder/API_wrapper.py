from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
from typing import Any, Dict, Iterator, Mapping, Tuple


_PROV_REGISTRY: Dict[int, "ProvMeta | None"] = {}


@dataclass(frozen=True)
class ProvMeta:
    """Metadata describing the provenance of an API-provided value."""

    app: str
    api: str
    call_id: int
    path: Tuple[str, ...]


class ProvScalarMixin:
    """Mixin that attaches provenance metadata to scalar builtin subclasses."""

    def __new__(cls, value: Any, meta: ProvMeta | None = None):
        obj = super().__new__(cls, value)
        if meta is None and isinstance(value, ProvScalarMixin):
            meta = value.prov
        _PROV_REGISTRY[id(obj)] = meta
        return obj

    @property
    def prov(self) -> ProvMeta | None:
        return _PROV_REGISTRY.get(id(self))


class ProvStr(ProvScalarMixin, str):
    """String value annotated with provenance metadata."""


class ProvInt(ProvScalarMixin, int):
    """Integer value annotated with provenance metadata."""


class ProvFloat(ProvScalarMixin, float):
    """Float value annotated with provenance metadata."""


class ProvBool(ProvScalarMixin, int):
    """Boolean value annotated with provenance metadata."""

    def __new__(cls, value: Any, meta: ProvMeta):
        normalized = bool(value)
        return super().__new__(cls, int(normalized), meta)

    def __bool__(self) -> bool:
        return bool(int(self))

    def __repr__(self) -> str:
        return bool.__repr__(bool(self))

    def __str__(self) -> str:
        return bool.__str__(bool(self))


def wrap_result(app: str, api: str, call_id: int, value: Any, path: Tuple[str, ...] = ()) -> Any:
    """
    Recursively wrap an API result so that provenance metadata follows scalar values.

    Lists and dictionaries are preserved while their contained scalars receive provenance metadata.
    Non JSON-like objects are returned untouched.
    """
    meta = ProvMeta(app, api, call_id, path)

    if isinstance(value, str):
        return ProvStr(value, meta)
    if isinstance(value, bool):
        return ProvBool(value, meta)
    if isinstance(value, int):
        return ProvInt(value, meta)
    if isinstance(value, float):
        return ProvFloat(value, meta)
    if isinstance(value, list):
        return [wrap_result(app, api, call_id, v, path + ("*",)) for v in value]
    if isinstance(value, dict):
        return {k: wrap_result(app, api, call_id, v, path + (k,)) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(wrap_result(app, api, call_id, v, path + ("*",)) for v in value)
    return value


def iter_provenance(value: Any) -> Iterator[ProvMeta]:
    """Yield every provenance metadata instance reachable within `value`."""
    if isinstance(value, ProvScalarMixin):
        meta = value.prov
        if meta is not None:
            yield meta
        return

    if isinstance(value, Mapping):
        for nested in value.values():
            yield from iter_provenance(nested)
        return

    if isinstance(value, (list, tuple, set)):
        for nested in value:
            yield from iter_provenance(nested)
        return


class Recorder:
    """Tracks API call identifiers and the data-dependency edges between calls."""

    def __init__(self) -> None:
        self.next_call_id: int = 0
        self.edges: list[Dict[str, Any]] = []

    def new_call_id(self) -> int:
        call_id = self.next_call_id
        self.next_call_id += 1
        return call_id

    def record_edge(self, src_meta: ProvMeta, dst_app: str, dst_api: str, dst_param: str, dst_call_id: int) -> None:
        self.edges.append(
            {
                "src_meta": src_meta,
                "dst": {
                    "app": dst_app,
                    "api": dst_api,
                    "param": dst_param,
                    "call_id": dst_call_id,
                },
                "bridge_var_names": set(),
                "bridge_snippets": [],
            }
        )


class AppWrapper:
    """Wraps a single AppWorld `apis.<app>` object to intercept API calls."""

    def __init__(self, real_app: Any, app_name: str, recorder: Recorder) -> None:
        self._real_app = real_app
        self._app_name = app_name
        self._recorder = recorder

    def __getattr__(self, api_name: str):
        real_func = getattr(self._real_app, api_name)

        @wraps(real_func)
        def wrapped_api(*args: Any, **kwargs: Any):
            call_id = self._recorder.new_call_id()

            for index, arg in enumerate(args):
                metas = set(iter_provenance(arg))
                for meta in metas:
                    self._recorder.record_edge(meta, self._app_name, api_name, f"arg[{index}]", call_id)

            for param_name, val in kwargs.items():
                metas = set(iter_provenance(val))
                for meta in metas:
                    self._recorder.record_edge(meta, self._app_name, api_name, param_name, call_id)

            raw_res = real_func(*args, **kwargs)
            return wrap_result(self._app_name, api_name, call_id, raw_res, ("success",))

        return wrapped_api


class APIsWrapper:
    """Top-level wrapper that proxies attribute access to per-application wrappers."""

    def __init__(self, real_apis: Any, recorder: Recorder) -> None:
        self._real = real_apis
        self._recorder = recorder

    def __getattr__(self, app_name: str):
        real_app = getattr(self._real, app_name)
        return AppWrapper(real_app, app_name, self._recorder)

    def close(self) -> None:
        close = getattr(self._real, "close", None)
        if callable(close):
            close()

    def __dir__(self) -> list[str]:
        return sorted(set(dir(self._real)) | {"close"})


__all__ = [
    "APIsWrapper",
    "AppWrapper",
    "ProvBool",
    "ProvFloat",
    "ProvInt",
    "ProvMeta",
    "ProvScalarMixin",
    "ProvStr",
    "Recorder",
    "iter_provenance",
    "wrap_result",
]

