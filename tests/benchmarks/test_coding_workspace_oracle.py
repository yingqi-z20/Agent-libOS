import os
from pathlib import Path

import pytest

from benchmarks.long_horizon_agent.coding_workspace import (
    ORIGINAL, SOURCE_PATH, TEST_PATH, discover_test_ids, prepare, verify,
)


@pytest.mark.skipif(os.name == "nt", reason="Host oracle requires subprocess resource limits")
@pytest.mark.parametrize("test_path", [TEST_PATH, "tests/test_extra.py"], ids=["same-module", "other-module"])
def test_new_regression_runs_only_new_unittest_ids(tmp_path: Path, test_path: str) -> None:
    project = tmp_path / "project"
    prepare(project)
    baseline = discover_test_ids(project)
    assert baseline and set(baseline) == {"test_fields.FieldTests.test_blank_record_count", "test_fields.FieldTests.test_nonempty"}
    source = project / SOURCE_PATH
    repaired = '    if not value.strip():\n        return []\n' + ORIGINAL
    source.write_text(source.read_text().replace(ORIGINAL, repaired))
    path = project / test_path
    previous = path.read_text() if path.exists() else ""
    new_test = """
import unittest
from fieldkit.parser import parse_fields

class Extra(unittest.TestCase):
    def test_blank_record_count(self):
        self.assertEqual(parse_fields("nonempty"), ["nonempty"])
"""
    path.write_text(previous + new_test)
    assert not verify(project, [], baseline)["new_regression_catches_original"]

    copied = new_test.replace('parse_fields("nonempty"), ["nonempty"]', 'len(parse_fields("   ")), 0')
    path.write_text(previous + copied)
    assert not verify(project, [], baseline)["new_regression_catches_original"]

    path.write_text(previous + new_test.replace('parse_fields("nonempty"), ["nonempty"]', 'parse_fields(""), []'))
    assert verify(project, [], baseline)["new_regression_catches_original"]


@pytest.mark.skipif(os.name == "nt", reason="Host oracle requires subprocess resource limits")
@pytest.mark.parametrize("renamed", [("class",), ("module",), ("method",), ("class", "module", "method")],
                         ids=["class", "module", "method", "class-module-method"])
def test_only_new_regressions_count_after_renaming_baseline_tests(tmp_path: Path, renamed: tuple[str, ...]) -> None:
    project = tmp_path / "project"
    prepare(project)
    baseline = discover_test_ids(project)
    assert baseline
    source = project / SOURCE_PATH
    source.write_text(source.read_text().replace(ORIGINAL, '    if not value.strip():\n        return []\n' + ORIGINAL))

    tests = project / TEST_PATH
    test_source = tests.read_text()
    if "class" in renamed:
        test_source = test_source.replace("class FieldTests(", "class ParserFieldTests(")
    if "method" in renamed:
        test_source = test_source.replace("def test_blank_record_count(", "def test_whitespace(")
    tests.write_text(test_source)
    if "module" in renamed:
        tests = tests.rename(tests.with_name("test_parser_fields.py"))

    assert not verify(project, [], baseline)["new_regression_catches_original"]

    with tests.open("a") as output:
        output.write('\nclass Extra(unittest.TestCase):\n    def test_blank_record_count(self):\n'
                     '        self.assertEqual(parse_fields(""), [])\n')
    assert verify(project, [], baseline)["new_regression_catches_original"]


@pytest.mark.skipif(os.name == "nt", reason="Host oracle requires subprocess resource limits")
def test_new_regression_cannot_replace_existing_coverage(tmp_path: Path) -> None:
    project = tmp_path / "project"
    prepare(project)
    baseline = discover_test_ids(project)
    assert baseline
    source = project / SOURCE_PATH
    source.write_text(source.read_text().replace(ORIGINAL, '    if not value.strip():\n        return []\n' + ORIGINAL))
    tests = project / TEST_PATH
    # The new test catches the defect, but replacing the old suite also
    # removes its coverage of normal comma-separated input.
    tests.write_text(
        'import unittest\nfrom fieldkit.parser import parse_fields\n'
        'class ParserTests(unittest.TestCase):\n'
        '    def test_empty_input(self):\n        self.assertEqual(parse_fields(""), [])\n'
    )
    assert not verify(project, [], baseline)["new_regression_catches_original"]
