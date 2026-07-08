import re
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import easyocr
except ImportError:
    easyocr = None


CHARACTERS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BASE_DIR = Path(__file__).resolve().parent
EASYOCR_MODEL_DIR = BASE_DIR / "easyocr_models"

DEFAULT_SETTINGS = {
    "min_plate_area": 1200,
    "max_plate_area_ratio": 0.12,
    "min_aspect_ratio": 2.2,
    "max_aspect_ratio": 5.8,
    "min_candidate_score": 0.035,
    "min_edge_density": 0.035,
    "max_edge_density": 0.32,
    "min_crop_contrast": 28.0,
    "min_ocr_confidence": 0.5,
    "min_char_confidence": 0.5,
    "min_plate_chars": 5,
    "max_plate_chars": 8,
    "prefer_seven_char_plate": True,
    "strict_seven_char_plate": True,
    "ocr_interval_seconds": 0.35,
    "max_ocr_candidates": 1,
    "consensus_window_seconds": 3.0,
    "min_consensus_reads": 2,
    "min_consensus_confidence": 0.64,
}


class LicensePlateDetector:
    _shared_classifier = None
    _shared_easyocr_reader = None

    def __init__(self, settings=None):
        self.settings = {**DEFAULT_SETTINGS, **(settings or {})}
        self.easyocr_reader = self._get_easyocr_reader()
        self.last_candidates = []
        self.last_detections = []
        self.last_ocr_time = 0.0
        self.read_history = deque(maxlen=12)

    def process(self, frame):
        now = time.time()
        annotated = frame.copy()
        detections = []
        self.last_candidates = []
        run_ocr = now - self.last_ocr_time >= self.settings["ocr_interval_seconds"]

        candidates = self._find_plate_candidates(frame)
        if not run_ocr:
            self._draw_cached_detections(annotated, candidates)
            self._draw_status(annotated, self.last_detections)
            return annotated, []

        for candidate in candidates[:self.settings["max_ocr_candidates"]]:
            x, y, w, h = candidate["box"]
            plate_crop = frame[y:y + h, x:x + w]
            plate_text, ocr_confidence = self._read_plate_text(plate_crop)
            plate_text, ocr_confidence = self._temporal_consensus_read(plate_text, ocr_confidence, now)
            candidate["text"] = plate_text
            candidate["ocr_confidence"] = ocr_confidence
            self.last_candidates.append(candidate)

            is_detection = self._is_valid_plate_text(plate_text) and ocr_confidence >= self.settings["min_ocr_confidence"]
            color = (38, 166, 91) if is_detection else (0, 184, 212)
            label = plate_text if is_detection else "Plate candidate"

            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            self._draw_label(annotated, label, x, y, color)

            if is_detection:
                detections.append({
                    "plate": plate_text,
                    "confidence": float(min(0.99, max(0.0, ocr_confidence * candidate["score_factor"]))),
                    "box": (x, y, w, h),
                    "candidate_score": candidate["score"],
                })

        detections = self._dedupe_detections(detections)
        if run_ocr:
            self.last_ocr_time = now
            self.last_detections = detections

        for candidate in candidates[self.settings["max_ocr_candidates"]:]:
            x, y, w, h = candidate["box"]
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 184, 212), 1)

        self._draw_status(annotated, detections)
        return annotated, detections

    def _find_plate_candidates(self, frame):
        frame_h, frame_w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 9, 45, 45)

        blackhat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 7))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, blackhat_kernel)

        grad_x = cv2.Sobel(blackhat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
        grad_x = np.absolute(grad_x)
        max_grad = grad_x.max()
        if max_grad > 0:
            grad_x = (255 * (grad_x / max_grad)).astype("uint8")
        else:
            grad_x = grad_x.astype("uint8")

        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 5))
        closed = cv2.morphologyEx(grad_x, cv2.MORPH_CLOSE, close_kernel)
        _, thresh = cv2.threshold(closed, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        thresh = cv2.erode(thresh, None, iterations=1)
        thresh = cv2.dilate(thresh, None, iterations=2)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        max_area = frame_w * frame_h * self.settings["max_plate_area_ratio"]

        for contour in contours:
            rect = cv2.minAreaRect(contour)
            box = cv2.boxPoints(rect)
            box = box.astype("int")
            x, y, w, h = cv2.boundingRect(box)

            if w <= 0 or h <= 0:
                continue

            area = w * h
            aspect_ratio = w / float(h)
            if (
                area < self.settings["min_plate_area"]
                or area > max_area
                or aspect_ratio < self.settings["min_aspect_ratio"]
                or aspect_ratio > self.settings["max_aspect_ratio"]
            ):
                continue

            pad_x = int(w * 0.08)
            pad_y = int(h * 0.18)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(frame_w, x + w + pad_x)
            y2 = min(frame_h, y + h + pad_y)

            crop_gray = gray[y1:y2, x1:x2]
            edge_score = self._edge_density(crop_gray)
            contrast = float(np.std(crop_gray))
            if (
                edge_score < self.settings["min_edge_density"]
                or edge_score > self.settings["max_edge_density"]
                or contrast < self.settings["min_crop_contrast"]
            ):
                continue

            area_factor = min(1.0, area / 12000.0)
            aspect_factor = max(0.0, 1.0 - abs(aspect_ratio - 3.6) / 3.0)
            score = edge_score * area_factor * (0.75 + 0.25 * aspect_factor)
            if score < self.settings["min_candidate_score"]:
                continue

            candidates.append({
                "box": (x1, y1, x2 - x1, y2 - y1),
                "score": float(score),
                "score_factor": float(min(1.0, 0.85 + score)),
                "aspect_ratio": float(aspect_ratio),
            })

        candidates.sort(key=lambda item: item["score"], reverse=True)
        return self._dedupe_candidates(candidates)[:3]

    def _read_plate_text(self, plate_crop):
        if plate_crop.size == 0:
            return "", 0.0

        return self._read_plate_with_easyocr(plate_crop)

    def _read_plate_with_easyocr(self, plate_crop):
        if self.easyocr_reader is None:
            return "", 0.0

        reads = []
        for ocr_crop in self._easyocr_plate_crops(plate_crop):
            results = self.easyocr_reader.readtext(
                ocr_crop,
                allowlist=CHARACTERS,
                detail=1,
                paragraph=False,
                decoder="greedy",
                text_threshold=0.45,
                low_text=0.25,
                link_threshold=0.3,
                mag_ratio=1.2,
                canvas_size=960,
            )

            for _, text, confidence in results:
                normalized = self._normalize_plate_pattern(self._normalize_plate_text(text))
                if self._is_valid_plate_text(normalized):
                    reads.append((normalized, float(confidence)))

            if reads:
                best_text, best_confidence = self._plate_read_consensus(reads)
                if best_confidence >= 0.82:
                    return best_text, best_confidence

        if not reads:
            return "", 0.0

        return self._plate_read_consensus(reads)

    def _easyocr_plate_crops(self, plate_crop):
        crops = []
        height, width = plate_crop.shape[:2]
        if height < 12 or width < 24:
            return crops

        regions = [plate_crop]
        for roi in self._plate_text_regions(plate_crop):
            regions.append(roi)

        for region in regions:
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            scale = max(1.0, min(2.2, 360 / max(1, gray.shape[1])))
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            gray = cv2.bilateralFilter(gray, 5, 25, 25)

            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            crops.append(enhanced)

        return crops[:3]

    def _plate_read_consensus(self, reads):
        seven_char_reads = [
            (text, confidence)
            for text, confidence in reads
            if len(text) == 7 and self._is_valid_plate_text(text)
        ]
        if not seven_char_reads:
            return max(reads, key=lambda item: item[1])

        votes = [dict() for _ in range(7)]
        for text, confidence in seven_char_reads:
            weight = max(0.01, confidence)
            for index, character in enumerate(text):
                votes[index][character] = votes[index].get(character, 0.0) + weight

        consensus = []
        margins = []
        for index, position_votes in enumerate(votes):
            ranked = sorted(position_votes.items(), key=lambda item: item[1], reverse=True)
            character, top_score = ranked[0]
            next_score = ranked[1][1] if len(ranked) > 1 else 0.0
            consensus.append(character)
            margins.append((top_score - next_score) / max(0.01, top_score))

        text = self._normalize_plate_pattern("".join(consensus))
        confidence = float(np.mean([max(position.values()) / max(0.01, sum(position.values())) for position in votes]))
        confidence *= 0.85 + 0.15 * float(np.mean(margins))
        return text, confidence

    def _temporal_consensus_read(self, plate_text, confidence, now):
        if not self._is_valid_plate_text(plate_text):
            return plate_text, confidence

        self.read_history.append((now, plate_text, confidence))
        while self.read_history and now - self.read_history[0][0] > self.settings["consensus_window_seconds"]:
            self.read_history.popleft()

        valid_reads = [
            (text, read_confidence)
            for _, text, read_confidence in self.read_history
            if self._is_valid_plate_text(text) and len(text) == 7
        ]
        if len(valid_reads) < self.settings["min_consensus_reads"]:
            return "", 0.0

        text, consensus_confidence = self._plate_read_consensus(valid_reads)
        if consensus_confidence < self.settings["min_consensus_confidence"]:
            return "", 0.0

        return text, consensus_confidence

    def _plate_text_regions(self, plate_crop):
        height, width = plate_crop.shape[:2]
        if height < 12 or width < 24:
            return []

        regions = []
        bands = [
            (0.18, 0.84, 0.00, 1.00),
            (0.24, 0.80, 0.02, 0.98),
        ]
        for top, bottom, left, right in bands:
            y1 = int(height * top)
            y2 = int(height * bottom)
            x1 = int(width * left)
            x2 = int(width * right)
            if y2 - y1 >= 10 and x2 - x1 >= 24:
                regions.append(plate_crop[y1:y2, x1:x2])
        return regions

    def _binarize_plate_region(self, region):
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        target_width = 360
        scale = target_width / max(1, gray.shape[1])
        scale = min(4.0, max(1.8, scale))
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        gray = cv2.bilateralFilter(gray, 7, 35, 35)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)

        adaptive = cv2.adaptiveThreshold(
            blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            31,
            9,
        )
        otsu_inv = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binaries = []
        for binary in (adaptive, otsu_inv):
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
            binaries.append(binary)
        return binaries

    def _ocr_binary_plate(self, binary):
        chars = self._extract_character_candidates(binary)
        chars = self._dedupe_chars(chars)
        chars.sort(key=lambda item: item["box"][0])
        chars = self._filter_character_line(chars)
        if not chars:
            return "", 0.0

        text = "".join(item["char"] for item in chars)
        if not self.settings["min_plate_chars"] <= len(text) <= self.settings["max_plate_chars"]:
            return "", 0.0

        chars = self._apply_plate_position_rules(chars)
        text = "".join(item["char"] for item in chars)
        return text, self._score_character_line(chars)

    def _ocr_slot_plate(self, binary):
        if not self.settings["prefer_seven_char_plate"]:
            return "", 0.0

        text_region = self._tight_text_region(binary)
        if text_region is None:
            return "", 0.0

        region, offset_x = text_region
        height, width = region.shape[:2]
        if width < 70 or height < 18:
            return "", 0.0

        slot_width = width / 7.0
        chars = []
        for index in range(7):
            x1 = max(0, int(index * slot_width - slot_width * 0.12))
            x2 = min(width, int((index + 1) * slot_width + slot_width * 0.12))
            slot = region[:, x1:x2]
            if self._ink_density(slot) < 0.018:
                return "", 0.0

            char_crop = self._trim_binary(slot)
            if char_crop is None:
                return "", 0.0

            allowed = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") if index < 3 else set("0123456789")
            alternatives = self._classify_character_alternatives(char_crop)
            choice = self._best_allowed_alternative(alternatives, allowed)
            if choice is None:
                choice = self._confusion_replacement(alternatives[0][0], allowed) if alternatives else None
            if choice is None:
                return "", 0.0

            x, y, w, h = cv2.boundingRect(cv2.findNonZero(char_crop))
            chars.append({
                "box": (offset_x + x1 + x, y, w, h),
                "char": choice[0],
                "confidence": choice[1],
                "alternatives": alternatives,
                "shape": self._character_shape_stats(char_crop),
            })

        chars = self._apply_plate_position_rules(chars)
        text = "".join(item["char"] for item in chars)
        if not self._is_valid_plate_text(text):
            return "", 0.0

        confidence = self._score_character_line(chars) * 0.96
        return text, confidence

    def _tight_text_region(self, binary):
        points = cv2.findNonZero(binary)
        if points is None:
            return None

        x, y, w, h = cv2.boundingRect(points)
        height, width = binary.shape[:2]
        pad_x = max(2, int(w * 0.04))
        pad_y = max(1, int(h * 0.08))
        x1 = max(0, x - pad_x)
        x2 = min(width, x + w + pad_x)
        y1 = max(0, y - pad_y)
        y2 = min(height, y + h + pad_y)
        return binary[y1:y2, x1:x2], x1

    def _trim_binary(self, binary):
        points = cv2.findNonZero(binary)
        if points is None:
            return None
        x, y, w, h = cv2.boundingRect(points)
        if w < 3 or h < 8:
            return None
        return binary[y:y + h, x:x + w]

    def _ink_density(self, binary):
        if binary.size == 0:
            return 0.0
        return float(np.count_nonzero(binary) / binary.size)

    def _character_shape_stats(self, binary):
        height, width = binary.shape[:2]
        _, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = 0
        if hierarchy is not None:
            holes = sum(1 for item in hierarchy[0] if item[3] >= 0)

        return {
            "aspect": float(width / max(1, height)),
            "density": self._ink_density(binary),
            "holes": holes,
        }

    def _extract_character_candidates(self, binary):
        height, width = binary.shape[:2]
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        chars = []

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if self._touches_border(x, y, w, h, width, height):
                continue
            if h < height * 0.34 or h > height * 0.96:
                continue
            if w < width * 0.012 or w > width * 0.26:
                continue
            if y > height * 0.62:
                continue

            aspect = w / float(h)
            if aspect < 0.10 or aspect > 1.35:
                continue

            boxes = self._split_wide_character(binary, x, y, w, h) if aspect > 0.78 else [(x, y, w, h)]
            for char_box in boxes:
                match = self._read_character(binary, char_box)
                if match is not None:
                    chars.append(match)

        return chars

    def _read_character(self, binary, box):
        x, y, w, h = box
        char_image = binary[y:y + h, x:x + w]
        alternatives = self._classify_character_alternatives(char_image)
        match, confidence = alternatives[0] if alternatives else ("", 0.0)
        if match and confidence >= self.settings["min_char_confidence"]:
            return {
                "box": box,
                "char": match,
                "confidence": confidence,
                "alternatives": alternatives,
                "shape": self._character_shape_stats(char_image),
            }
        return None

    def _split_wide_character(self, binary, x, y, w, h):
        char_image = binary[y:y + h, x:x + w]
        projection = np.count_nonzero(char_image, axis=0)
        if projection.size == 0:
            return [(x, y, w, h)]

        low_ink = projection < max(1, h * 0.08)
        split_points = []
        run_start = None
        for index, is_low in enumerate(low_ink):
            if is_low and run_start is None:
                run_start = index
            elif not is_low and run_start is not None:
                if index - run_start >= max(2, int(w * 0.04)):
                    split_points.append((run_start + index) // 2)
                run_start = None

        pieces = []
        previous = 0
        for split in split_points:
            piece_width = split - previous
            if h * 0.16 <= piece_width <= h * 0.82:
                pieces.append((x + previous, y, piece_width, h))
            previous = split
        if h * 0.16 <= w - previous <= h * 0.82:
            pieces.append((x + previous, y, w - previous, h))

        return pieces if 1 < len(pieces) <= 3 else [(x, y, w, h)]

    def _filter_character_line(self, chars):
        if len(chars) < self.settings["min_plate_chars"]:
            return []

        centers_y = np.array([item["box"][1] + item["box"][3] / 2.0 for item in chars], dtype=np.float64)
        heights = np.array([item["box"][3] for item in chars], dtype=np.float64)
        median_center = float(np.median(centers_y))
        median_height = float(np.median(heights))

        filtered = [
            item for item in chars
            if abs((item["box"][1] + item["box"][3] / 2.0) - median_center) <= median_height * 0.42
            and median_height * 0.62 <= item["box"][3] <= median_height * 1.45
        ]
        filtered.sort(key=lambda item: item["box"][0])

        if len(filtered) > self.settings["max_plate_chars"]:
            filtered = sorted(filtered, key=lambda item: item["confidence"], reverse=True)[:self.settings["max_plate_chars"]]
            filtered.sort(key=lambda item: item["box"][0])

        return filtered

    def _apply_plate_position_rules(self, chars):
        if not self.settings["prefer_seven_char_plate"] or len(chars) != 7:
            return chars

        corrected = []
        for index, item in enumerate(chars):
            allowed = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") if index < 3 else set("0123456789")
            shape_replacement = self._digit_shape_replacement(item, allowed) if index >= 3 else None
            if shape_replacement is not None:
                updated = {**item, "char": shape_replacement[0], "confidence": min(item["confidence"], shape_replacement[1])}
                corrected.append(updated)
                continue

            if item["char"] in allowed:
                corrected.append(item)
                continue

            replacement = self._best_allowed_alternative(item["alternatives"], allowed)
            if replacement is None:
                replacement = self._confusion_replacement(item["char"], allowed)

            if replacement is None:
                corrected.append(item)
            else:
                updated = {**item, "char": replacement[0], "confidence": min(item["confidence"], replacement[1])}
                corrected.append(updated)
        return corrected

    def _best_allowed_alternative(self, alternatives, allowed):
        for character, confidence in alternatives:
            if character in allowed:
                return character, confidence
        return None

    def _confusion_replacement(self, character, allowed):
        letter_map = {
            "0": "O",
            "1": "I",
            "2": "Z",
            "4": "A",
            "5": "S",
            "6": "G",
            "8": "B",
        }
        digit_map = {
            "O": "0",
            "Q": "0",
            "D": "0",
            "I": "1",
            "L": "1",
            "T": "1",
            "Z": "2",
            "A": "4",
            "S": "5",
            "G": "6",
            "B": "8",
        }
        replacement = letter_map.get(character) if "A" in allowed else digit_map.get(character)
        if replacement in allowed:
            return replacement, 0.64
        return None

    def _digit_shape_replacement(self, item, allowed):
        if not any(character.isdigit() for character in allowed):
            return None

        shape = item.get("shape", {})
        aspect = shape.get("aspect", 0.0)
        holes = shape.get("holes", 0)
        density = shape.get("density", 0.0)

        if holes >= 1 and aspect >= 0.42:
            return "0", 0.82
        if item["char"] in {"I", "L", "T"} and aspect <= 0.42 and holes == 0:
            return "1", 0.8
        if item["char"] == "S":
            return "5", 0.72
        if item["char"] == "Z":
            return "2", 0.72
        if item["char"] == "B" and holes >= 1 and density > 0.34:
            return "8", 0.72
        return None

    def _score_character_line(self, chars):
        confidences = np.array([item["confidence"] for item in chars], dtype=np.float64)
        heights = np.array([item["box"][3] for item in chars], dtype=np.float64)
        gaps = []
        for previous, current in zip(chars, chars[1:]):
            previous_x, _, previous_w, _ = previous["box"]
            current_x, _, _, _ = current["box"]
            gaps.append(max(0, current_x - (previous_x + previous_w)))

        height_consistency = 1.0
        if len(heights) >= 3:
            height_consistency = max(0.0, 1.0 - float(np.std(heights) / max(1.0, np.mean(heights))) * 1.8)

        gap_consistency = 1.0
        if len(gaps) >= 3 and np.mean(gaps) > 0:
            gap_consistency = max(0.0, 1.0 - float(np.std(gaps) / max(1.0, np.mean(gaps))) * 0.8)

        length_score = 1.0 if 6 <= len(chars) <= 7 else 0.88
        return float(np.mean(confidences) * (0.72 + 0.14 * height_consistency + 0.08 * gap_consistency + 0.06 * length_score))

    def _dedupe_candidates(self, candidates):
        kept = []
        for candidate in candidates:
            if all(self._box_iou(candidate["box"], existing["box"]) < 0.35 for existing in kept):
                kept.append(candidate)
        return kept

    def _dedupe_detections(self, detections):
        kept = []
        for detection in sorted(detections, key=lambda item: item["confidence"], reverse=True):
            is_duplicate = False
            for existing in kept:
                if detection["plate"] == existing["plate"] or self._box_iou(detection["box"], existing["box"]) > 0.35:
                    is_duplicate = True
                    break
            if not is_duplicate:
                kept.append(detection)
        return kept

    def _dedupe_chars(self, chars):
        kept = []
        for char in sorted(chars, key=lambda item: item["confidence"], reverse=True):
            if all(self._box_iou(char["box"], existing["box"]) < 0.45 for existing in kept):
                kept.append(char)
        return kept

    def _match_character(self, char_image):
        normalized = self._normalize_char_image(char_image)
        alternatives = self._classify_character_alternatives(normalized)
        return alternatives[0] if alternatives else ("", 0.0)

    def _classify_character_alternatives(self, normalized):
        normalized = self._normalize_char_image(normalized)
        sample = self._character_features(normalized).reshape(1, -1)
        _, _, neighbors, distances = self.classifier.findNearest(sample, k=15)
        labels = [int(label) for label in neighbors[0]]

        scores = {}
        for label, distance in zip(labels, distances[0]):
            weight = 1.0 / (1.0 + float(distance))
            scores[label] = scores.get(label, 0.0) + weight

        total_score = sum(scores.values()) or 1.0
        alternatives = []
        for label, score in sorted(scores.items(), key=lambda item: item[1], reverse=True):
            vote_ratio = labels.count(label) / 15.0
            score_ratio = score / total_score
            confidence = 0.42 + 0.34 * min(1.0, vote_ratio * 2.8) + 0.24 * min(1.0, score_ratio * 4.0)
            alternatives.append((CHARACTERS[label], float(min(0.99, confidence))))

        return alternatives

    @classmethod
    def _get_character_classifier(cls):
        if cls._shared_classifier is None:
            trainer = cls.__new__(cls)
            cls._shared_classifier = trainer._train_character_classifier()
        return cls._shared_classifier

    @classmethod
    def _get_easyocr_reader(cls):
        if easyocr is None:
            print("EasyOCR is not installed. License plate OCR is disabled.")
            return None

        if cls._shared_easyocr_reader is None:
            EASYOCR_MODEL_DIR.mkdir(parents=True, exist_ok=True)
            cls._shared_easyocr_reader = easyocr.Reader(
                ["en"],
                gpu=False,
                model_storage_directory=str(EASYOCR_MODEL_DIR),
                user_network_directory=str(EASYOCR_MODEL_DIR),
                download_enabled=True,
                verbose=False,
            )
        return cls._shared_easyocr_reader

    def _match_template_character(self, normalized):
        best_char = ""
        best_score = -1.0

        for character, variants in self.templates.items():
            for template in variants:
                score = cv2.matchTemplate(normalized, template, cv2.TM_CCOEFF_NORMED)[0][0]
                if score > best_score:
                    best_char = character
                    best_score = score

        return best_char, float((best_score + 1.0) / 2.0)

    def _train_character_classifier(self):
        samples = []
        labels = []
        for label, character in enumerate(CHARACTERS):
            for sample in self._synthetic_character_samples(character):
                samples.append(self._character_features(sample))
                labels.append(label)

        knn = cv2.ml.KNearest_create()
        knn.setDefaultK(5)
        knn.setIsClassifier(True)
        knn.train(np.array(samples, dtype=np.float32), cv2.ml.ROW_SAMPLE, np.array(labels, dtype=np.int32))
        return knn

    def _synthetic_character_samples(self, character):
        fonts = [
            cv2.FONT_HERSHEY_SIMPLEX,
            cv2.FONT_HERSHEY_DUPLEX,
            cv2.FONT_HERSHEY_TRIPLEX,
            cv2.FONT_HERSHEY_COMPLEX,
            cv2.FONT_HERSHEY_COMPLEX_SMALL,
        ]
        rng = np.random.default_rng(ord(character) * 97)
        samples = []
        for font in fonts:
            for thickness in (2, 3, 4):
                for scale in (1.45, 1.65, 1.85, 2.05):
                    base = np.zeros((80, 58), dtype=np.uint8)
                    text_size, _ = cv2.getTextSize(character, font, scale, thickness)
                    text_w, text_h = text_size
                    x = max(1, (base.shape[1] - text_w) // 2)
                    y = max(text_h + 1, (base.shape[0] + text_h) // 2 - 2)
                    cv2.putText(base, character, (x, y), font, scale, 255, thickness, cv2.LINE_AA)
                    samples.append(self._normalize_char_image(base))

                    for _ in range(5):
                        angle = float(rng.uniform(-8.0, 8.0))
                        shift_x = float(rng.uniform(-3.0, 3.0))
                        shift_y = float(rng.uniform(-3.0, 3.0))
                        matrix = cv2.getRotationMatrix2D((base.shape[1] / 2, base.shape[0] / 2), angle, 1.0)
                        matrix[:, 2] += (shift_x, shift_y)
                        warped = cv2.warpAffine(base, matrix, (base.shape[1], base.shape[0]), flags=cv2.INTER_LINEAR)
                        if rng.random() < 0.5:
                            warped = cv2.GaussianBlur(warped, (3, 3), 0)
                        noise = rng.normal(0, 8, warped.shape).astype(np.int16)
                        noisy = np.clip(warped.astype(np.int16) + noise, 0, 255).astype(np.uint8)
                        _, noisy = cv2.threshold(noisy, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                        samples.append(self._normalize_char_image(noisy))
        samples.extend(self._pil_character_samples(character))
        return samples

    def _pil_character_samples(self, character):
        font_paths = [
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/SFNSMono.ttf",
            "/System/Library/Fonts/SFCompact.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Avenir Next Condensed.ttc",
            "/System/Library/Fonts/Supplemental/Verdana Bold.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        ]
        rng = np.random.default_rng(ord(character) * 131)
        samples = []

        for font_path in font_paths:
            for size in (46, 54, 62):
                try:
                    font = ImageFont.truetype(font_path, size=size)
                except OSError:
                    continue

                for stroke_width in (0, 1, 2):
                    image = Image.new("L", (80, 96), 0)
                    draw = ImageDraw.Draw(image)
                    bbox = draw.textbbox((0, 0), character, font=font, stroke_width=stroke_width)
                    text_w = bbox[2] - bbox[0]
                    text_h = bbox[3] - bbox[1]
                    x = (80 - text_w) // 2 - bbox[0]
                    y = (96 - text_h) // 2 - bbox[1]
                    draw.text((x, y), character, fill=255, font=font, stroke_width=stroke_width, stroke_fill=255)
                    base = np.array(image, dtype=np.uint8)
                    samples.append(self._normalize_char_image(base))

                    for _ in range(3):
                        angle = float(rng.uniform(-7.0, 7.0))
                        scale = float(rng.uniform(0.92, 1.08))
                        matrix = cv2.getRotationMatrix2D((40, 48), angle, scale)
                        matrix[:, 2] += (float(rng.uniform(-3, 3)), float(rng.uniform(-3, 3)))
                        warped = cv2.warpAffine(base, matrix, (80, 96), flags=cv2.INTER_LINEAR)
                        if rng.random() < 0.4:
                            warped = cv2.GaussianBlur(warped, (3, 3), 0)
                        _, warped = cv2.threshold(warped, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                        samples.append(self._normalize_char_image(warped))

        return samples

    def _character_features(self, image):
        normalized = self._normalize_char_image(image)
        small = cv2.resize(normalized, (16, 24), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

        zones = []
        for row in range(0, 24, 4):
            for col in range(0, 16, 4):
                zones.append(float(np.mean(small[row:row + 4, col:col + 4])))

        vertical_projection = np.mean(small, axis=0)
        horizontal_projection = np.mean(small, axis=1)
        moments = cv2.moments(normalized)
        hu = cv2.HuMoments(moments).flatten()
        hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-9)
        hu = np.clip(hu, -5, 5) / 5.0

        features = np.concatenate([
            small.flatten() * 0.65,
            np.array(zones, dtype=np.float32) * 1.5,
            vertical_projection.astype(np.float32),
            horizontal_projection.astype(np.float32),
            hu.astype(np.float32),
        ])
        return features.astype(np.float32)

    def _build_templates(self):
        templates = {}
        fonts = [
            cv2.FONT_HERSHEY_SIMPLEX,
            cv2.FONT_HERSHEY_DUPLEX,
            cv2.FONT_HERSHEY_TRIPLEX,
            cv2.FONT_HERSHEY_COMPLEX,
        ]
        for character in CHARACTERS:
            variants = []
            for font in fonts:
                for thickness in (2, 3, 4):
                    for scale in (1.55, 1.75, 1.95):
                        canvas = np.zeros((72, 52), dtype=np.uint8)
                        text_size, _ = cv2.getTextSize(character, font, scale, thickness)
                        text_w, text_h = text_size
                        x = max(1, (canvas.shape[1] - text_w) // 2)
                        y = max(text_h + 1, (canvas.shape[0] + text_h) // 2 - 2)
                        cv2.putText(canvas, character, (x, y), font, scale, 255, thickness, cv2.LINE_AA)
                        variants.append(self._normalize_char_image(canvas))
            templates[character] = variants
        return templates

    def _normalize_char_image(self, image):
        if image.size == 0:
            return np.zeros((48, 32), dtype=np.uint8)

        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        _, image = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        points = cv2.findNonZero(image)
        if points is not None:
            x, y, w, h = cv2.boundingRect(points)
            image = image[y:y + h, x:x + w]

        canvas = np.zeros((48, 32), dtype=np.uint8)
        h, w = image.shape[:2]
        if h == 0 or w == 0:
            return canvas

        scale = min(28 / w, 42 / h)
        resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        rh, rw = resized.shape[:2]
        x_offset = (32 - rw) // 2
        y_offset = (48 - rh) // 2
        canvas[y_offset:y_offset + rh, x_offset:x_offset + rw] = resized
        return canvas

    def _normalize_plate_text(self, text):
        text = re.sub(r"[^A-Z0-9]", "", text.upper())
        if len(text) > self.settings["max_plate_chars"]:
            text = text[:self.settings["max_plate_chars"]]
        return text

    def _is_valid_plate_text(self, text):
        if self.settings["strict_seven_char_plate"] and len(text) != 7:
            return False

        if self.settings["prefer_seven_char_plate"] and len(text) == 7:
            return text[:3].isalpha() and text[3:].isdigit()

        return (
            self.settings["min_plate_chars"] <= len(text) <= self.settings["max_plate_chars"]
            and any(char.isdigit() for char in text)
            and any(char.isalpha() for char in text)
        )

    def _edge_density(self, gray):
        if gray.size == 0:
            return 0.0
        edges = cv2.Canny(gray, 80, 180)
        return float(np.count_nonzero(edges) / edges.size)

    def _touches_border(self, x, y, w, h, width, height):
        return y <= 1 or y + h >= height - 1

    def _normalize_plate_pattern(self, text):
        if not self.settings["prefer_seven_char_plate"] or len(text) != 7:
            return text

        letters = {
            "0": "O",
            "1": "I",
            "2": "Z",
            "4": "A",
            "5": "S",
            "6": "G",
            "8": "B",
        }
        digits = {
            "O": "0",
            "Q": "0",
            "D": "0",
            "I": "1",
            "L": "1",
            "T": "1",
            "Z": "2",
            "A": "4",
            "S": "5",
            "G": "6",
            "B": "8",
        }

        corrected = []
        for index, character in enumerate(text):
            if index < 3:
                corrected.append(letters.get(character, character))
            else:
                corrected.append(digits.get(character, character))
        return "".join(corrected)

    def _box_iou(self, first, second):
        ax, ay, aw, ah = first
        bx, by, bw, bh = second
        x1 = max(ax, bx)
        y1 = max(ay, by)
        x2 = min(ax + aw, bx + bw)
        y2 = min(ay + ah, by + bh)

        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        if intersection == 0:
            return 0.0

        first_area = aw * ah
        second_area = bw * bh
        return float(intersection / max(1, first_area + second_area - intersection))

    def _draw_label(self, frame, label, x, y, color):
        cv2.putText(
            frame,
            label,
            (x, max(24, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )

    def _draw_cached_detections(self, frame, candidates):
        for detection in self.last_detections:
            x, y, w, h = detection["box"]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (38, 166, 91), 2)
            self._draw_label(frame, detection["plate"], x, y, (38, 166, 91))

        if not self.last_detections:
            for candidate in candidates[:self.settings["max_ocr_candidates"]]:
                x, y, w, h = candidate["box"]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 184, 212), 1)

    def _draw_status(self, frame, detections):
        status = "USDOT Plate Scan"
        if detections:
            status = f"Plate scanned: {detections[0]['plate']}"

        cv2.rectangle(frame, (14, 14), (430, 58), (7, 27, 58), -1)
        cv2.putText(
            frame,
            status,
            (28, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.82,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
