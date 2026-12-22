import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).parent.parent / "examples"


@pytest.fixture(scope="module")
def rows(tmp_path_factory):
    """The table for the saved output of `cmot`, by stem and filtration."""
    # The first line has the arguments.
    _, output = (EXAMPLES / "benchmarks" / "cmot").read_text().split("\n", 1)
    resolution = tmp_path_factory.mktemp("cmot") / "resolution.txt"
    resolution.write_text(output)
    table = subprocess.run(
        [sys.executable, EXAMPLES / "cmot_table.py", resolution],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    names = table[0].split(",")
    rows = {}
    for line in table[1:]:
        row = dict(zip(names, line.split(","), strict=True))
        bidegree = int(row["stem"]), int(row["filtration"])
        rows.setdefault(bidegree, []).append(row)
    return rows


def test_h_1_powers(rows):
    """h_1^3 is free, and h_1^4 survives but is killed by tau."""
    [cube], [fourth] = rows[3, 3], rows[4, 4]
    assert (cube["weight"], cube["tau_torsion"], cube["h1"]) == ("3", "", "0")
    assert (fourth["weight"], fourth["tau_torsion"]) == ("4", "1")


def test_h_0_squared_h_2(rows):
    """h_0^2 h_2 = tau h_1^3."""
    [h_0_h_2] = rows[3, 2]
    assert (h_0_h_2["weight"], h_0_h_2["h0"]) == ("2", "tau^1*0")


def test_classical_ranks(rows):
    """The free summands are classical Ext, here in stem 14 and by filtration."""
    free = {
        s: sum(row["tau_torsion"] == "" for row in rows.get((14, s), []))
        for s in range(1, 7)
    }
    assert free == {1: 0, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1}


@pytest.mark.parametrize("num_lines", [10, 60, 252])
def test_cut_off_input(num_lines):
    """Output that was cut off at the end of a line is refused."""
    lines = (EXAMPLES / "benchmarks" / "cmot").read_text().splitlines(keepends=True)
    assert len(lines) > num_lines + 1
    result = subprocess.run(
        [sys.executable, EXAMPLES / "cmot_table.py", "-"],
        input="".join(lines[1 : num_lines + 1]),
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "missing" in result.stderr or "cut off" in result.stderr


def test_empty_input():
    """Input without generators is refused with a reason."""
    result = subprocess.run(
        [sys.executable, EXAMPLES / "cmot_table.py", "/dev/null"],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "no generators" in result.stderr
