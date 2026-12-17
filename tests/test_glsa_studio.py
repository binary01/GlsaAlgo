import unittest

import glsa_studio


class TestGLSAStudio(unittest.TestCase):
    def test_select_task_indices(self):
        class Dataset:
            targets = [0, 1, 5, 6, 7, 8, 9]

        self.assertEqual(glsa_studio.select_task_indices(Dataset(), 1), [0, 1])
        self.assertEqual(
            glsa_studio.select_task_indices(Dataset(), 2),
            [2, 3, 4, 5, 6],
        )

    def test_select_task_indices_honors_limit(self):
        class Dataset:
            targets = [0, 0, 0, 5, 5, 5]

        self.assertEqual(
            glsa_studio.select_task_indices(Dataset(), 1, limit=2),
            [0, 1],
        )

    def test_transforms_are_cifar_normalized(self):
        train_transform, evaluation_transform = glsa_studio.make_transforms()
        normalize = next(
            transform
            for transform in evaluation_transform.transforms
            if hasattr(transform, "mean") and hasattr(transform, "std")
        )
        self.assertEqual(normalize.mean, [0.485, 0.456, 0.406])
        self.assertEqual(normalize.std, [0.229, 0.224, 0.225])
        self.assertIsNotNone(train_transform)


if __name__ == "__main__":
    unittest.main()
