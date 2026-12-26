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

    def resolve(self, name):
        if name not in self._components:
            raise ValueError(f"Unknown component: {name}")
        return self._components[name]

    def create(self, name, **params):
        return self.resolve(name)(**params)

    def name_of(self, component):
        """Round-trip a configured component by its registered name, never an import path."""
        for name, cls in self._components.items():
            if type(component) is cls:
                return name
        raise ValueError(f"Unregistered component: {type(component).__name__}")


components = ComponentRegistry()
