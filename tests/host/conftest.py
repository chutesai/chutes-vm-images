import os
import sys

# chutes.guest is not an installed package: the tests import it from host-tools/scripts/.
_HOST_SCRIPTS = os.path.join(
    os.path.dirname(__file__), os.pardir, os.pardir, "host-tools", "scripts"
)
if os.path.abspath(_HOST_SCRIPTS) not in sys.path:
    sys.path.insert(0, os.path.abspath(_HOST_SCRIPTS))
