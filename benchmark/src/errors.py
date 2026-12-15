class InvalidScientificConfiguration(ValueError):
    """A proposal violates an explicit, reviewed parameter constraint."""


class InfrastructureError(RuntimeError):
    """Execution cannot proceed on the current system."""


class BackendError(InfrastructureError):
    """The contracted estimator or native dispatch was unavailable."""


class IntegrityError(InfrastructureError):
    """Pinned inputs, manifests, or persisted artifacts do not agree."""

