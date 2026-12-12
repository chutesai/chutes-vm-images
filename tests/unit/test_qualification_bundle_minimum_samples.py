"""qualification-bundle.py takes the per-row sample floor as --minimum-samples (1-9, default 3)
and passes it to the renderer, which admits fewer than three only on that caller's word."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _bundle_tool():
    spec = importlib.util.spec_from_file_location(
        "qualification_bundle_tool", ROOT / "guest-tools/scripts/qualification-bundle.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


REQUIRED = [
    "--provenance", "p", "--provenance-signature", "p.sig", "--public-key", "k.pub",
    "--capture-public-key", "c.pub", "--receipt", "r.json",
    "--evidence", "e.json", "--evidence-signature", "e.sig",
]


@pytest.mark.parametrize(
    "action,extra",
    [
        ("produce", ["--signing-key", "s.key", "--output", "o.json"]),
        ("verify", ["--bundle", "b.json", "--bundle-signature", "b.sig"]),
    ],
)
def test_both_actions_take_the_sample_floor(action, extra):
    tool = _bundle_tool()
    parser = tool.build_parser()
    args = parser.parse_args([action, *REQUIRED, *extra])
    assert args.minimum_samples == tool.MINIMUM_SAMPLES == 3
    assert parser.parse_args([action, *REQUIRED, *extra, "--minimum-samples", "1"]).minimum_samples == 1
    for refused in ("0", "10", "x"):
        with pytest.raises(SystemExit):
            parser.parse_args([action, *REQUIRED, *extra, "--minimum-samples", refused])


def test_both_actions_pass_the_floor_and_the_renderer_admits_it_only_below_three():
    source = (ROOT / "guest-tools/scripts/qualification-bundle.py").read_text()
    assert source.count("minimum_samples=args.minimum_samples,") == 2
    assert (
        "minimum_samples=minimum_samples,\n"
        "        single_boot_ok=minimum_samples < MINIMUM_SAMPLES,"
    ) in source
