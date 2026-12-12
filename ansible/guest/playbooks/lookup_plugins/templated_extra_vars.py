"""This run's extra-vars whose name or value is a template.

Ansible templates a variable lazily, in the context of each task that reads it, so a Jinja extra-var can resolve
differently where the first play checks it and where a later play reads it. Returns, sorted, every extra-var whose
name or value holds ``{{``, ``{%``, ``{#`` or ``#jinja2:`` at any depth (an ``!unsafe`` value is reported too).
"""

from collections.abc import Mapping

from ansible.plugins.lookup import LookupBase
from ansible.utils.vars import load_extra_vars

MARKERS = ("{{", "{%", "{#", "#jinja2:")


def holds_template(value) -> bool:
    """Whether ``value`` (an extra-var's name or value) holds a Jinja marker at any depth."""

    if isinstance(value, Mapping):
        return any(
            holds_template(key) or holds_template(item) for key, item in value.items()
        )
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(holds_template(item) for item in value)
    text = value if isinstance(value, str) else str(value)
    return any(marker in text for marker in MARKERS)


class LookupModule(LookupBase):
    def run(self, terms, variables=None, **kwargs):
        return sorted(
            str(name)
            for name, value in load_extra_vars(self._loader).items()
            if holds_template(name) or holds_template(value)
        )
