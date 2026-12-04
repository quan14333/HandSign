"""Concurrency and exact-value checks for optional request-time caches."""

from contextlib import ExitStack, contextmanager
import os
from threading import Event, Thread
from unittest.mock import patch

import numpy as np

import record
import sign_eval.evaluator as evaluator_module
import sign_eval.landmarks as landmark_ops
from sign_eval.evaluator import SignEvaluator
from sign_eval.landmarks import LandmarkSequence


def test_evaluation_landmarkers_reuse_lock_and_cleanup():
    record.close_evaluation_landmarkers()
    created, closed = [], []

    @contextmanager
    def fake_handle(index):
        yield index
        closed.append(index)

    def make(stack):
        created.append(1)
        return tuple(stack.enter_context(fake_handle(i)) for i in range(3))

    started, acquired = Event(), Event()

    def other_request():
        started.set()
        with ExitStack() as stack:
            assert record.evaluation_landmarkers(stack) == (0, 1, 2)
            acquired.set()

    try:
        with patch.dict(os.environ, {"HANDSIGN_REUSE_LANDMARKERS": "1"}), \
             patch.object(record, "create_landmarkers", side_effect=make):
            with ExitStack() as stack:
                assert record.evaluation_landmarkers(stack) == (0, 1, 2)
                worker = Thread(target=other_request)
                worker.start()
                assert started.wait(2)
                assert not acquired.wait(0.05)
            worker.join(2)
            assert not worker.is_alive() and acquired.is_set()
            assert len(created) == 1 and closed == []
            record.close_evaluation_landmarkers()
            assert sorted(closed) == [0, 1, 2]
    finally:
        record.close_evaluation_landmarkers()


def test_reference_distribution_reuses_exact_values_without_dropping_templates():
    evaluator_module._distribution_cache.clear()
    evaluator = SignEvaluator()
    label = next(label for label, details in evaluator.calibration["labels"].items()
                 if len(details["reference_files"]) == 31
                 and tuple(details["required_regions"]) != evaluator_module.DEFAULT_REQUIRED_REGIONS)
    references = evaluator._load_references(label)
    required = tuple(evaluator.calibration["labels"][label]["required_regions"])
    top_k = int(evaluator.calibration["labels"][label]["top_k"])
    original = evaluator_module.calculate_dtw
    counts = []

    def measure_call(*args, **kwargs):
        counts[-1] += 1
        return original(*args, **kwargs)

    original_distance = landmark_ops.frame_distance
    original_normalization = landmark_ops.zscore_normalize_sequence

    def same_distance(a, b):
        return original_distance(a, b)

    def same_normalization(sequence):
        return original_normalization(sequence)

    try:
        with patch.dict(os.environ, {"HANDSIGN_CACHE_REFERENCE_DTW": "1"}), \
             patch.object(evaluator_module, "calculate_dtw", side_effect=measure_call):
            counts.append(0)
            first = evaluator._reference_distribution(label, references, required, top_k)
            counts.append(0)
            second = SignEvaluator()._reference_distribution(label, references, required, top_k)
            changed = references.copy()
            filename, original_reference = changed[0]
            altered = original_reference.landmarks.copy()
            altered[0, 0, 0] += 0.01
            changed[0] = (filename, LandmarkSequence(altered))
            counts.append(0)
            evaluator._reference_distribution(label, changed, required, top_k)
            counts.append(0)
            evaluator._reference_distribution(label, references, required, top_k + 1)
            with patch.object(landmark_ops, "frame_distance", same_distance):
                counts.append(0)
                distance_changed = SignEvaluator()._reference_distribution(
                    label, references, required, top_k)
            with patch.object(landmark_ops, "zscore_normalize_sequence", same_normalization):
                counts.append(0)
                normalization_changed = SignEvaluator()._reference_distribution(
                    label, references, required, top_k)
            counts.append(0)
            SignEvaluator()._reference_distribution(label, references, required, top_k)
        assert counts == [465, 0, 465, 465, 465, 465, 0]
        assert len(first) == len(second) == 31
        assert np.array_equal(first, second)
        assert np.array_equal(first, distance_changed)
        assert np.array_equal(first, normalization_changed)
        with patch.dict(os.environ, {"HANDSIGN_CACHE_REFERENCE_DTW": "0"}):
            uncached = SignEvaluator()._reference_distribution(label, references, required, top_k)
        assert np.array_equal(first, uncached)
    finally:
        evaluator_module._distribution_cache.clear()
