import tempfile
import unittest
from pathlib import Path

from generate_analysis_figures import REQUIRED_REPORTS, validate_required_reports


class AnalysisFigureTests(unittest.TestCase):
    def test_missing_reports_are_listed_before_figure_generation(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaises(FileNotFoundError) as error:
                validate_required_reports(Path(temporary_directory))

        message = str(error.exception)
        for filename in REQUIRED_REPORTS:
            self.assertIn(filename, message)
        self.assertIn("README.md", message)

    def test_validation_accepts_all_required_reports(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            report_dir = Path(temporary_directory)
            for filename in REQUIRED_REPORTS:
                (report_dir / filename).touch()

            validate_required_reports(report_dir)


if __name__ == "__main__":
    unittest.main()
