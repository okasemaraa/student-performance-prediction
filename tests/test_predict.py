import numpy as np
import pytest

import src.config as config
import src.predict as predict_mod
import src.train as train_mod
from src.config import FEATURE_SPECS, MODEL_KEYS, SCENARIOS


def _sample_student(scenario: str) -> dict:
    student = {
        "school": "GP",
        "sex": "F",
        "age": 17,
        "address": "U",
        "famsize": "GT3",
        "Pstatus": "T",
        "Medu": 3,
        "Fedu": 3,
        "Mjob": "other",
        "Fjob": "services",
        "reason": "course",
        "guardian": "mother",
        "traveltime": 1,
        "studytime": 2,
        "failures": 0,
        "schoolsup": "no",
        "famsup": "yes",
        "paid": "no",
        "activities": "yes",
        "nursery": "yes",
        "higher": "yes",
        "internet": "yes",
        "romantic": "no",
        "famrel": 4,
        "freetime": 3,
        "goout": 3,
        "Dalc": 1,
        "Walc": 2,
        "health": 4,
        "absences": 4,
    }
    if scenario == "A":
        student["G1"] = 12
        student["G2"] = 13
    return student


class _StubModel:
    def __init__(self, value: float):
        self._value = value

    def predict(self, _X):
        return np.array([self._value], dtype=float)


@pytest.fixture(scope="module")
def temp_models_dir(tmp_path_factory):
    models_dir = tmp_path_factory.mktemp("models")
    mp = pytest.MonkeyPatch()
    mp.setattr(config, "MODELS_DIR", models_dir)
    try:
        train_mod.main()
        yield models_dir
    finally:
        mp.undo()


@pytest.mark.parametrize("scenario", list(SCENARIOS))
@pytest.mark.parametrize("model_key", MODEL_KEYS)
def test_predict_grade_valid_all_models(monkeypatch, temp_models_dir, scenario, model_key):
    monkeypatch.setattr(config, "MODELS_DIR", temp_models_dir)
    student = _sample_student(scenario)

    pred = predict_mod.predict_grade(student, scenario=scenario, model_key=model_key)

    assert isinstance(pred, float)
    assert 0.0 <= pred <= 20.0
    assert pred == predict_mod.predict_grade(student, scenario=scenario, model_key=model_key)


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [(-5.5, 0.0), (0.0, 0.0), (12.5, 12.5), (20.0, 20.0), (27.3, 20.0)],
)
def test_predict_grade_clips_to_0_20(monkeypatch, raw_value, expected):
    monkeypatch.setattr(predict_mod, "load_model", lambda _s, _m: _StubModel(raw_value))
    student = _sample_student("B")

    assert predict_mod.predict_grade(student, "B", "random_forest") == expected


def test_predict_grade_missing_key_raises(monkeypatch):
    monkeypatch.setattr(predict_mod, "load_model", lambda _s, _m: _StubModel(10.0))

    student_b = _sample_student("B")
    del student_b["age"]
    with pytest.raises(ValueError, match="kurang"):
        predict_mod.predict_grade(student_b, "B", "random_forest")

    student_a = _sample_student("B")
    with pytest.raises(ValueError, match="kurang"):
        predict_mod.predict_grade(student_a, "A", "random_forest")


def test_predict_grade_extra_key_raises(monkeypatch):
    monkeypatch.setattr(predict_mod, "load_model", lambda _s, _m: _StubModel(10.0))

    student_b = _sample_student("A")
    with pytest.raises(ValueError, match="berlebih"):
        predict_mod.predict_grade(student_b, "B", "random_forest")

    student_a = _sample_student("A")
    student_a["extra_col"] = 1
    with pytest.raises(ValueError, match="berlebih"):
        predict_mod.predict_grade(student_a, "A", "random_forest")


@pytest.mark.parametrize("bad_input", [None, [], "student", 123])
def test_predict_grade_non_dict_raises(monkeypatch, bad_input):
    monkeypatch.setattr(predict_mod, "load_model", lambda _s, _m: _StubModel(10.0))
    with pytest.raises(ValueError):
        predict_mod.predict_grade(bad_input, "B", "random_forest")


@pytest.mark.parametrize(
    ("feature", "bad_value"),
    [
        ("school", "XX"),
        ("sex", 1),
        ("Mjob", "engineer"),
        ("age", 14),
        ("age", 23),
        ("age", 17.5),
        ("age", "17"),
        ("absences", -1),
        ("absences", 94),
        ("absences", True),
        ("failures", False),
    ],
)
def test_predict_grade_invalid_feature_value_raises(monkeypatch, feature, bad_value):
    monkeypatch.setattr(predict_mod, "load_model", lambda _s, _m: _StubModel(10.0))
    student = _sample_student("B")
    student[feature] = bad_value

    with pytest.raises(ValueError):
        predict_mod.predict_grade(student, "B", "random_forest")


@pytest.mark.parametrize(("feature", "bad_value"), [("G1", -1), ("G1", 21), ("G2", 21), ("G2", 10.5)])
def test_predict_grade_invalid_grade_features_in_scenario_a(monkeypatch, feature, bad_value):
    monkeypatch.setattr(predict_mod, "load_model", lambda _s, _m: _StubModel(10.0))
    student = _sample_student("A")
    student[feature] = bad_value

    with pytest.raises(ValueError):
        predict_mod.predict_grade(student, "A", "random_forest")


def test_predict_grade_accepts_all_int_boundaries(monkeypatch):
    monkeypatch.setattr(predict_mod, "load_model", lambda _s, _m: _StubModel(11.0))

    for col, spec in FEATURE_SPECS.items():
        if spec["kind"] != "int":
            continue
        scenario = "A" if col in ("G1", "G2") else "B"
        for bound in (spec["min"], spec["max"]):
            student = _sample_student(scenario)
            student[col] = bound
            assert predict_mod.predict_grade(student, scenario, "random_forest") == 11.0


def test_predict_grade_invalid_scenario_or_model_key():
    student = _sample_student("B")
    with pytest.raises(ValueError):
        predict_mod.predict_grade(student, "C", "random_forest")
    with pytest.raises(ValueError):
        predict_mod.predict_grade(student, "B", "svm")


def test_predict_grade_missing_model_file_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models_empty")
    student = _sample_student("B")
    with pytest.raises(FileNotFoundError):
        predict_mod.predict_grade(student, "B", "random_forest")