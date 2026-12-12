"""This ansible-playbook run's command-line sources, for the checkpoint key.

Returns ``inventory_sources``, ``config_file``, ``extra_vars_files`` (every ``-e @FILE``),
``extra_var_names`` (every name an extra-var sets) and ``selection`` (tags, skip-tags, start-at-task, step and
limit, with the tag defaults of Ansible's environment and configuration).
"""

import os

from ansible.plugins.lookup import LookupBase
from ansible.utils.vars import load_extra_vars

from ansible import constants as C
from ansible import context


class LookupModule(LookupBase):
    def run(self, terms, variables=None, **kwargs):
        raw = [str(item) for item in context.CLIARGS.get("extra_vars", ())]
        return [
            {
                "inventory_sources": [
                    os.path.abspath(str(source))
                    for source in context.CLIARGS.get("inventory", ())
                ],
                "config_file": C.CONFIG_FILE or "",
                "extra_vars_files": [
                    os.path.abspath(item[1:]) for item in raw if item.startswith("@")
                ],
                "extra_var_names": sorted(load_extra_vars(self._loader)),
                "selection": {
                    "tags": sorted(
                        str(tag) for tag in context.CLIARGS.get("tags") or ()
                    ),
                    "skip_tags": sorted(
                        str(tag) for tag in context.CLIARGS.get("skip_tags") or ()
                    ),
                    "start_at_task": str(context.CLIARGS.get("start_at_task") or ""),
                    "step": bool(context.CLIARGS.get("step")),
                    "subset": str(context.CLIARGS.get("subset") or ""),
                },
            }
        ]
