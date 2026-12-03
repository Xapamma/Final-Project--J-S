import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from ml import bank_statment_processor as processor
from ml.quality_checks import run_checks


class ConfigurablePeopleTests(unittest.TestCase):
    def test_default_and_custom_names_write_expected_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / '.data'
            for name in ('savanna', 'jillian', 'alex', 'sam'):
                (data / name).mkdir(parents=True)
            frame = pd.DataFrame({'description': ['example']})
            with patch.object(processor, 'DATA_FOLDER', str(data)), patch.object(processor, 'process_person', return_value=frame):
                with patch.object(processor.pd.DataFrame, 'to_csv') as write:
                    with patch.object(sys, 'argv', ['processor']):
                        processor.main()
                    self.assertEqual([call.args[0] for call in write.call_args_list], ['savanna_transactions.csv', 'jillian_transactions.csv'])
                    write.reset_mock()
                    with patch.object(sys, 'argv', ['processor', '--person-a', 'alex', '--person-b', 'sam']):
                        processor.main()
                    self.assertEqual([call.args[0] for call in write.call_args_list], ['alex_transactions.csv', 'sam_transactions.csv'])

    def test_rejects_duplicate_and_path_names(self):
        for args in (['--person-a', 'same', '--person-b', 'same'], ['--person-a', '../other']):
            with patch.object(sys, 'argv', ['processor', *args]), self.assertRaises(SystemExit):
                processor.main()

    def test_custom_person_quality_check_uses_matching_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'alex_transactions.csv'
            source.write_text('date,description,amount,main_category,sub_category,bank,account\n2025-01-01,Store,-4,Food,Groceries,Bank,Checking\n2025-01-02,Pay,10,Income,Pay,Bank,Checking\n')
            output = Path(tmp) / 'quality.md'
            with patch('ml.quality_checks.raw_file_summary', return_value=pd.DataFrame()), patch('ml.quality_checks.pd.read_csv', return_value=pd.read_csv(source, parse_dates=['date'])) as read:
                run_checks('alex', out=str(output))
            self.assertEqual(read.call_args.args[0], 'alex_transactions.csv')
            self.assertIn('alex', output.read_text())


if __name__ == '__main__':
    unittest.main()
