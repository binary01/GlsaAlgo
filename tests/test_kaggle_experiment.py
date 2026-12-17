import unittest

import kaggle_experiment


class TestKaggleExperiment(unittest.TestCase):
    def test_validation_split_is_stratified_and_repeatable(self):
        labels = [label for label in range(10) for _ in range(20)]

        first_train, first_validation = kaggle_experiment.make_validation_split(
            labels,
            seed=19,
        )
        second_train, second_validation = kaggle_experiment.make_validation_split(
            labels,
            seed=19,
        )

        self.assertEqual(first_train, second_train)
        self.assertEqual(first_validation, second_validation)
        self.assertFalse(set(first_train) & set(first_validation))
        self.assertEqual(
            set(first_train) | set(first_validation),
            set(range(len(labels))),
        )
        for label in range(10):
            validation_count = sum(
                labels[index] == label for index in first_validation
            )
            self.assertEqual(validation_count, 2)

    def test_single_run_summary_does_not_claim_zero_variance(self):
        run = {
            "algorithm": "glsa_h_selected",
            "task1_initial_accuracy": 90.0,
            "task1_final_accuracy": 89.0,
            "task2_final_accuracy": 70.0,
            "task1_forgetting_percentage_points": 1.0,
            "average_final_accuracy": 79.5,
        }

        summary = kaggle_experiment.summarize_runs([run])

        self.assertEqual(summary["glsa_h_selected"]["runs"], 1)
        self.assertIsNone(
            summary["glsa_h_selected"]["average_final_accuracy"]["std"]
        )

    def test_final_run_freezes_settings_across_methods_and_seeds(self):
        self.assertEqual(kaggle_experiment.SEEDS, [7, 17, 27, 37, 47])
        self.assertEqual(kaggle_experiment.ALPHA_INIT_CANDIDATES, [0.25])
        self.assertEqual(kaggle_experiment.LR_T2_CANDIDATES, [5e-4])
        self.assertEqual(kaggle_experiment.GLSA_H_CONFIG["alpha_init"], 0.25)
        self.assertEqual(kaggle_experiment.LR_T2, 5e-4)

        specs = kaggle_experiment.experiment_specs()
        self.assertEqual(len(specs), len(kaggle_experiment.ALGORITHMS) + 1)
        self.assertTrue(all(spec[2] == 0.25 for spec in specs))
        self.assertTrue(all(spec[3] == 5e-4 for spec in specs))
        self.assertTrue(all(spec[4] == 0.0 for spec in specs))


if __name__ == "__main__":
    unittest.main()
