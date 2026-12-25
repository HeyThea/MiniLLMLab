"""Linear supervised pipeline with training-only fitting."""

from .core import Component, Estimator, Transformer, check_splits


class Pipeline(Component):
    def __init__(self, steps):
        self.steps = steps

    def get_params(self, deep=True):
        params = {"steps": self.steps}
        if deep:
            for name, step in self.steps:
                params[name] = step
                params.update({f"{name}__{key}": value for key, value in step.get_params().items()})
        return params

    def set_params(self, **params):
        steps = [(name, step.clone()) for name, step in params.pop("steps", self.steps)]
        named = dict(steps)
        for name in params:
            root, _, _ = name.partition("__")
            if root not in named:
                raise ValueError(f"Unknown pipeline step: {root}")
        for name, value in params.items():
            if "__" not in name:
                if not isinstance(value, Component):
                    raise ValueError(f"{name} must be a Component")
                named[name] = value.clone()
        for name, value in params.items():
            root, separator, nested = name.partition("__")
            if separator:
                named[root].set_params(**{nested: value})
        self.steps = [(name, named[name]) for name, _ in steps]
        self._clear_state()
        return self

    def validate(self, schema):
        if not self.steps:
            raise ValueError("Pipeline needs an estimator")
        names = [name for name, _ in self.steps]
        if len(set(names)) != len(names) or any(not name or "__" in name for name in names):
            raise ValueError("Pipeline step names must be unique, nonempty and exclude __")
        for index, (name, step) in enumerate(self.steps):
            expected = Estimator if index == len(self.steps) - 1 else Transformer
            if not isinstance(step, expected):
                raise ValueError(f"{name} must implement {expected.__name__}")
            if step.input_schema != schema:
                raise ValueError(f"{name} expects {step.input_schema}, received {schema}")
            if isinstance(step, Transformer):
                schema = step.output_schema
        return self

    @staticmethod
    def _transform(step, data):
        result = step.transform(data)
        result.require(data.role, step.output_schema)
        if result.identities != data.identities:
            raise ValueError("Transformer must preserve row identities/order; use DatasetBuilder to expand")
        return result

    def fit(self, train, *, validation, directory):
        self._clear_state()
        train.require("train")
        validation.require("validation", train.schema)
        check_splits(train, validation)
        self.validate(train.schema)
        steps = [(name, step.clone()) for name, step in self.steps]
        for _, step in steps[:-1]:
            step.fit(train)
            train = self._transform(step, train)
            validation = self._transform(step, validation)
        steps[-1][1].fit(train, validation=validation, directory=directory)
        self.steps_ = steps
        return self

    def transform(self, data):
        if not hasattr(self, "steps_"):
            raise ValueError("Pipeline is not fitted")
        for _, step in self.steps_[:-1]:
            data.require(schema=step.input_schema)
            data = self._transform(step, data)
        return data

    def predict(self, data):
        return self.estimator_.predict(self.transform(data))

    @property
    def estimator_(self):
        if not hasattr(self, "steps_"):
            raise ValueError("Pipeline is not fitted")
        return self.steps_[-1][1]
