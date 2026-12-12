import os

from fixtures.env import *  # noqa


def pytest_configure(config):
    """Set up environment variables before any modules are imported."""
    os.environ["MINER_SS58"] = "5E6xfU3oNU7y1a7pQwoc31fmUjwBZ2gKcNCw8EXsdtCQieUQ"
    os.environ["MINER_OWNER_SS58"] = "5E6xfU3oNU7y1a7pQwoc31fmUjwBZ2gKcNCw8EXsdtCQieUQ"

    os.environ["PATH"] = f"{os.environ['PATH']}:./bin"

    os.environ["ALLOWED_VALIDATORS"] = (
        "5E6xfU3oNU7y1a7pQwoc31fmUjwBZ2gKcNCw8EXsdtCQieUQ,5DAAnrj7VHTz5kZ8Yx9T6UzU6Fv5fV8qD5T4v4k1zX7N6P4Y"
    )

    os.environ.setdefault("DEBUG", "false")


pytest_configure(None)

from fixtures.http import *  # noqa
