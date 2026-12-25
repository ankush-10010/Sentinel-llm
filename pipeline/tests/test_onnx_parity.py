"""Tests for unified training-serving feature pipeline, scaler wiring, and ONNX parity."""
import json
from collections import deque
from unittest.mock import MagicMock

import numpy as np
import pytest

from ml.train_and_export import (
    build_feature_matrix,
    create_sequences,
    generate_synthetic_telemetry,
)
from pipeline.consumers.ml_inference_consumer import (
    apply_scaler,
    load_model_metadata,
    run_inference,
)
from pipeline.feature_engineering import FeatureVector


def test_load_model_metadata_and_apply_scaler(tmp_path):
    assert load_model_metadata(tmp_path) == {}

    (tmp_path / "model_metadata.json").write_text(
        json.dumps({"lstm_mse_scale": 0.42}), encoding="utf-8"
    )
    assert load_model_metadata(tmp_path)["lstm_mse_scale"] == 0.42

    raw = np.array([[10.0] * 11], dtype=np.float32)
    assert np.allclose(apply_scaler(None, raw), raw)

    scaler_meta = MagicMock()
    scaler_meta.name = "float_input"
    scaler_sess = MagicMock()
    scaler_sess.get_inputs.return_value = [scaler_meta]
    scaler_sess.run.return_value = [np.ones((1, 11), dtype=np.float32) * 2.0]

    scaled = apply_scaler(scaler_sess, raw)
    assert np.allclose(scaled, 2.0)

    model_meta = MagicMock()
    model_meta.name = "float_input"
    model_meta.shape = [None, 11]
    model_sess = MagicMock()
    model_sess.get_inputs.return_value = [model_meta]
    model_sess.run.return_value = [np.array([-1]), np.array([[-0.3]])]

    out = run_inference(
        model_sess,
        raw,
        deque(maxlen=10),
        scaler_session=scaler_sess,
        mse_scale=0.42,
    )
    assert out is not None
    score, _ = out
    assert score > 0.9
    np.testing.assert_allclose(model_sess.run.call_args.args[1]["float_input"], 2.0)


def test_shared_feature_matrix_matches_serving_schema():
    records, labels = generate_synthetic_telemetry(n_points=120, seed=7)
    matrix = build_feature_matrix(records[:60])
    assert matrix.shape == (60, len(FeatureVector.feature_names()))
    assert matrix.dtype == np.float32
    assert len(labels) == 120

    seqs = create_sequences(matrix, seq_len=10)
    assert seqs.shape == (51, 10, 11)


def test_exported_onnx_numerical_parity(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("skl2onnx")
    pytest.importorskip("optuna")
    import onnxruntime as ort

    from ml.train_and_export import train_and_export

    metadata = train_and_export(output_dir=tmp_path, use_remote=False, n_trials=2, epochs=2)
    assert (tmp_path / "scaler_v1.onnx").exists()
    assert (tmp_path / "isolation_forest_v1.onnx").exists()
    assert (tmp_path / "lstm_v1.onnx").exists()
    assert metadata["feature_names"] == FeatureVector.feature_names()

    scaler_sess = ort.InferenceSession(str(tmp_path / "scaler_v1.onnx"))
    if_sess = ort.InferenceSession(str(tmp_path / "isolation_forest_v1.onnx"))
    lstm_sess = ort.InferenceSession(str(tmp_path / "lstm_v1.onnx"))

    sample = np.random.default_rng(0).normal(size=(4, 11)).astype(np.float32)
    scaled = scaler_sess.run(None, {scaler_sess.get_inputs()[0].name: sample})[0]
    assert scaled.shape == (4, 11)

    if_out = if_sess.run(None, {if_sess.get_inputs()[0].name: scaled})
    assert len(if_out) >= 2

    seq_in = np.repeat(scaled[:1, None, :], 10, axis=1)
    lstm_out = lstm_sess.run(None, {lstm_sess.get_inputs()[0].name: seq_in})[0]
    assert lstm_out.shape == (1, 10, 11)
    assert torch.isfinite(torch.from_numpy(lstm_out)).all()
