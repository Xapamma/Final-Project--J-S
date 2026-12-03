import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd

from ml.person_labels import labeled_paths, label_from_path
from ml.make_figures import amount_effect_chart, bar_chart
from ml.model_comparison import cross_person_comparison


class PersonLabelTests(unittest.TestCase):
    def test_labels_from_filenames_and_duplicate_rejection(self):
        self.assertEqual(label_from_path('private/alex_transactions_labeled.csv'), 'Alex')
        self.assertEqual(label_from_path('savanna_transactions.csv'), 'Savanna')
        self.assertEqual(label_from_path('sam.csv'), 'Sam')
        with self.assertRaises(ValueError):
            labeled_paths(['alex.csv', 'alex_transactions.csv'])

    def test_comparison_writes_filename_labels(self):
        from ml.model_comparison import main
        scores = pd.DataFrame({'accuracy': [0.5], 'macro_f1': [0.4]},
                              index=pd.Index(['model'], name='method'))
        selections = pd.DataFrame({'fold': [1], 'method': ['model']})
        with tempfile.TemporaryDirectory() as directory:
            output = str(Path(directory) / 'comparison')
            with patch('sys.argv', ['comparison', '--person-a', 'alex_transactions.csv',
                                    '--person-b', 'sam_transactions_labeled.csv', '--output', output]), \
                 patch('ml.model_comparison.load_dataset', return_value=pd.DataFrame()), \
                 patch('ml.model_comparison.tuned_within_person_cv', side_effect=lambda df: (scores.copy(), selections.copy(), None)), \
                 patch('ml.model_comparison.cross_person_comparison', side_effect=lambda people: pd.DataFrame({'train': list(people)})):
                main()
            table = pd.read_csv(Path(directory) / 'tables' / 'comparison_scores.csv')
            self.assertEqual(table.person.tolist(), ['Alex', 'Sam'])

    def test_figures_use_names_in_tables(self):
        scores = pd.read_csv('results/tables/tuned_comparison_nov19_scores.csv')
        scores['person'] = scores['person'].replace({'Savanna': 'Alex', 'Jillian': 'Sam'})
        ablation = pd.read_csv('results/tables/feature_ablation_scores.csv', dtype={'fold': str})
        ablation['train_person'] = ablation['train_person'].replace({'Savanna': 'Alex', 'Jillian': 'Sam'})
        chart = bar_chart(scores, 'accuracy', 'Accuracy')
        amount = amount_effect_chart(ablation)
        for svg in (chart, amount):
            self.assertIn('Alex', svg)
            self.assertIn('Sam', svg)
            self.assertNotIn('Savanna', svg)

    def test_cross_person_uses_supplied_names(self):
        frame = pd.DataFrame({'description': ['x'], 'main_category': ['Food']})
        class Model:
            def predict(self, features):
                return ['Food']
        with patch('ml.model_comparison.load_labeled', side_effect=lambda x: x), \
             patch('ml.model_comparison._select_feature_variant', return_value=('description', {})), \
             patch('ml.model_comparison._fit_tuned_model', return_value=(Model(), {'status': 'ok'}, [[1]])):
            result = cross_person_comparison({'Alex': frame, 'Sam': frame})
        self.assertEqual(set(zip(result['train'], result['test'])), {('Alex', 'Sam'), ('Sam', 'Alex')})


if __name__ == '__main__':
    unittest.main()
