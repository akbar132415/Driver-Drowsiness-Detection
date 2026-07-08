import unittest

from license_plate_detector import DEFAULT_SETTINGS, LicensePlateDetector


class LicensePlateDetectorTests(unittest.TestCase):
    def setUp(self):
        self.detector = LicensePlateDetector.__new__(LicensePlateDetector)
        self.detector.settings = DEFAULT_SETTINGS.copy()

    def test_normalizes_common_letter_digit_confusions(self):
        self.assertEqual(self.detector._normalize_plate_pattern("ABO12S8"), "ABO1258")

    def test_accepts_expected_seven_character_pattern(self):
        self.assertTrue(self.detector._is_valid_plate_text("ABC1234"))
        self.assertFalse(self.detector._is_valid_plate_text("123ABCD"))

    def test_box_iou_detects_overlap(self):
        overlap = self.detector._box_iou((0, 0, 100, 40), (50, 0, 100, 40))
        self.assertAlmostEqual(overlap, 1 / 3)


if __name__ == "__main__":
    unittest.main()
