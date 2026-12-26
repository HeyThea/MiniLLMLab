"""Configuration-only cloning and explicit data roles."""

import inspect
from copy import deepcopy

from minillmlab.artifacts import object_digest


class Component:
    """Constructor arguments are configuration; learned attributes end in `_`."""

    def get_params(self, deep=True):
        params = {name: getattr(self, name) for name, parameter in
                  inspect.signature(type(self).__init__).parameters.items()
                  if name != "self" and parameter.kind not in (
                      parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)}
        if deep:
            for name, value in list(params.items()):
                if isinstance(value, Component):
                    params.update({f"{name}__{key}": item
                                   for key, item in value.get_params().items()})
        return params

    def set_params(self, **params):
        direct = self.get_params(deep=False)
        # Validate the complete request before mutating configuration.
        for name in params:
            root, separator, nested = name.partition("__")
            if root not in direct:
                raise ValueError(f"Unknown parameter: {name}")
            target = params.get(root, direct[root])
            if separator and (not isinstance(target, Component) or nested not in target.get_params()):
                raise ValueError(f"Unknown nested parameter: {name}")
        for name, value in params.items():
            if "__" not in name:
                setattr(self, name, value)
        for name, value in params.items():
            root, separator, nested = name.partition("__")
            if separator:
                getattr(self, root).set_params(**{nested: value})
        self._clear_state()
        return self

    def _clear_state(self):
        for name in list(vars(self)):
            if name.endswith("_") and not name.startswith("_"):
                delattr(self, name)

    def clone(self):
        def copy_config(value):
            if isinstance(value, Component):
                return value.clone()
            if isinstance(value, list):
                return [copy_config(item) for item in value]
            if isinstance(value, tuple):
                return tuple(copy_config(item) for item in value)
            if isinstance(value, dict):
                return {key: copy_config(item) for key, item in value.items()}
            return deepcopy(value)
        return type(self)(**copy_config(self.get_params(deep=False)))


class Transformer(Component):
    input_schema = None
    output_schema = None

    def fit(self, data):
        data.require("train")
        self.fitted_ = True
        return self

    def transform(self, data):
        raise NotImplementedError


class Estimator(Component):
    input_schema = None

    def validate(self):
        """Validate configuration before an experiment claims its output."""

    def save(self, path):
        raise NotImplementedError

    @classmethod
    def load(cls, path, **options):
        raise NotImplementedError

    def load_options(self, *, evaluation=False):
        """Distinguish a lossless reload from an optional inference precision change."""
        return {}

    def release(self):
        """Free any large fitted resources before loading another copy."""

    def runtime_metadata(self):
        return {}

    def fit(self, train, *, validation, directory):
        raise NotImplementedError

    def predict(self, data):
        raise NotImplementedError


class DatasetBuilder(Component):
    """Build examples after splitting source records; may change row counts."""

    def build(self, data):
        raise NotImplementedError


class DatasetView:
    """A copied, nonempty collection with immutable schema/role metadata.

    source_id must identify the raw record *before* sample expansion.
    """

    __slots__ = ("_records", "_role", "_schema")

    def __init__(self, records, *, role, schema):
        if role not in ("train", "validation", "test", "predict"):
            raise ValueError(f"Unknown dataset role: {role}")
        if not isinstance(schema, str) or not schema:
            raise ValueError("Dataset schema must be a nonempty string")
        records = deepcopy(list(records))
        if not records:
            raise ValueError("Dataset cannot be empty")
        for row in records:
            for key in ("sample_id", "source_id"):
                if not isinstance(row.get(key), str) or not row[key]:
                    raise ValueError(f"Every row requires a nonempty {key}")
        if len({row["sample_id"] for row in records}) != len(records):
            raise ValueError("Duplicate sample_id within dataset")
        self._records, self._role, self._schema = records, role, schema

    @property
    def records(self):
        return deepcopy(self._records)

    @property
    def role(self):
        return self._role

    @property
    def schema(self):
        return self._schema

    @property
    def fingerprint(self):
        return object_digest({"schema": self.schema, "role": self.role, "records": self._records})

    @property
    def identities(self):
        return [(row["sample_id"], row["source_id"]) for row in self._records]

    def require(self, role=None, schema=None):
        if role is not None and self.role != role:
            raise ValueError(f"Expected {role} data, received {self.role}")
        if schema is not None and self.schema != schema:
            raise ValueError(f"Expected schema {schema}, received {self.schema}")

    def __len__(self):
        return len(self._records)


def check_splits(*datasets):
    """Detect leakage by source identity, including expanded samples."""
    seen = set()
    for data in datasets:
        sources = {source for _, source in data.identities}
        if seen & sources:
            raise ValueError(f"Source records overlap between splits: {sorted(seen & sources)[:3]}")
        seen.update(sources)
