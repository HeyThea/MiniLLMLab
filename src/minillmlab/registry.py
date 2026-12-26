"""Explicit component factories. Configuration never supplies an import path."""

from .core import Component


class ComponentRegistry:
    def __init__(self):
        self._components = {}

    def register(self, name, component):
        if not isinstance(name, str) or not name or name in self._components:
            raise ValueError(f"Invalid or duplicate component name: {name}")
        if not isinstance(component, type) or not issubclass(component, Component):
            raise TypeError("Expected a Component class")
        self._components[name] = component

    def create(self, name, **params):
        if name not in self._components:
            raise ValueError(f"Unknown component: {name}")
        return self._components[name](**params)


components = ComponentRegistry()
