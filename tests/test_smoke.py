"""
Smoke tests do pipeline multimodal.

Carrega app.py como módulo (fora do runtime real do Streamlit, que apenas
emite avisos "missing ScriptRunContext" em vez de falhar) e exercita as
funções centrais de cada estágio: fuzzy, Random Forest, XGBoost e o
combinador de Risco Multimodal. Não testam a interface visual — servem
para pegar erros de import/runtime a cada push/PR, antes de chegar no
navegador.
"""

import importlib.util
import warnings
from pathlib import Path

import pytest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture(scope="module")
def app_module():
    warnings.filterwarnings("ignore")
    spec = importlib.util.spec_from_file_location("app_under_test", APP_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_app_module_imports_without_exceptions(app_module):
    assert app_module.APP_VERSION


def test_fuzzy_anomaly_labels(app_module):
    assert app_module.fuzzy_anomaly(0.05)["label"] == "Leve"
    assert app_module.fuzzy_anomaly(0.50)["label"] == "Moderado"
    assert app_module.fuzzy_anomaly(0.95)["label"] == "Severo"


def test_random_forest_probability_is_bounded(app_module):
    probability = app_module.simulate_recovery_probability(
        asia="C", uems=25, lems=25, age=40, neuro_level="C6",
        days_since_trauma=30, anomaly_score=0.2,
    )
    assert 0.0 < probability < 1.0


def test_xgboost_probability_is_bounded(app_module):
    probability = app_module.simulate_recovery_probability_xgboost(
        asia="C", uems=25, lems=25, age=40, neuro_level="C6",
        days_since_trauma=30, anomaly_score=0.2,
    )
    assert 0.0 < probability < 1.0


def test_multimodal_risk_scenario_from_article(app_module):
    """MRI 'Leve' + quadro clínico grave deve resultar em Risco Multimodal Alto (Seção 3.3)."""
    probability = app_module.simulate_recovery_probability(
        asia="A", uems=2, lems=1, age=55, neuro_level="C5",
        days_since_trauma=20, anomaly_score=0.10,
    )
    fuzzy_label = app_module.fuzzy_anomaly(0.10)["label"]
    visual_risk = app_module.classify_visual_only_risk(fuzzy_label)
    multimodal_risk = app_module.classify_multimodal_risk(probability)

    assert fuzzy_label == "Leve"
    assert visual_risk == "Baixo"
    assert multimodal_risk == "Alto"
    assert visual_risk != multimodal_risk


def test_report_persistence(app_module, tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "REPORTS_DIR", tmp_path)
    payload = {"teste": True}
    saved_path = app_module.persist_execution_report(payload)
    assert saved_path.exists()
    assert saved_path.parent == tmp_path
    assert payload["embedding_path"] is None


def test_report_persistence_with_embedding(app_module, tmp_path, monkeypatch):
    """O embedding real da ResNet50 deve ser salvo à parte e referenciado no relatório."""
    import numpy as np

    monkeypatch.setattr(app_module, "REPORTS_DIR", tmp_path)
    payload = {"teste": True}
    fake_embedding = np.zeros(2048, dtype=np.float32)

    saved_path = app_module.persist_execution_report(payload, embedding=fake_embedding)

    assert saved_path.exists()
    assert payload["embedding_dim"] == 2048
    embedding_path = tmp_path / "embeddings" / Path(payload["embedding_path"]).name
    assert embedding_path.exists()


def test_synthetic_dataset_includes_fuzzy_category(app_module):
    """A categoria fuzzy deve entrar como atributo do modelo, não só o escore contínuo (Seção 3.3)."""
    X, _ = app_module._build_synthetic_clinical_dataset()
    assert "Grau Fuzzy" in X.columns


def test_patient_features_include_fuzzy_category(app_module):
    patient_X = app_module.build_patient_features(
        asia="A", uems=2, lems=1, age=55, neuro_level="C5",
        days_since_trauma=20, anomaly_score=0.10,
    )
    assert patient_X["Grau Fuzzy"].iloc[0] == pytest.approx(app_module.fuzzy_anomaly(0.10)["grade"])


def test_xgboost_shap_importance_runs(app_module):
    shap_df = app_module.simulate_shap_importance_xgboost(
        asia="C", uems=25, lems=25, age=40, neuro_level="C6",
        days_since_trauma=30, anomaly_score=0.2,
    )
    assert "Grau Fuzzy" in shap_df["Variável"].values


def _image(array):
    import numpy as np
    from PIL import Image

    return Image.fromarray(np.asarray(array).astype("uint8"))


def test_fallback_anomaly_score_is_not_stuck_at_floor(app_module):
    """Regressão: entropia com density=True travava o escore em 0.05 para quase toda imagem."""
    import numpy as np

    rng = np.random.default_rng(0)
    low = app_module._fallback_anomaly_score(_image(rng.normal(90, 8, (256, 256)).clip(0, 255)))
    mid = app_module._fallback_anomaly_score(_image(rng.normal(90, 50, (256, 256)).clip(0, 255)))
    high = app_module._fallback_anomaly_score(_image(rng.integers(0, 256, (256, 256))))

    assert 0.05 < low < mid < high < 0.95


def test_anomaly_score_reports_fallback(app_module, monkeypatch):
    """Quando o backend real falha, a origem do escore precisa dizer isso."""
    import numpy as np

    def broken(_image):
        raise app_module.ModelBackendError("backend indisponível")

    monkeypatch.setattr(app_module, "extract_resnet_embedding", broken)
    _, embedding, source = app_module.simulate_anomaly_score(_image(np.zeros((64, 64))))

    assert embedding is None
    assert source["method"] == "heuristica_reserva"
    assert "backend indisponível" in source["fallback_reason"]


def test_anomaly_score_reports_isolation_forest(app_module, monkeypatch, tmp_path):
    """Com backend e imagens de referência, a origem deve ser o Isolation Forest."""
    import numpy as np

    rng = np.random.default_rng(0)
    for index in range(10):
        _image(rng.integers(0, 256, (32, 32))).save(tmp_path / f"{index}.png")

    def fake_embedding(image):
        return np.resize(np.asarray(image.convert("L"), dtype=np.float32), 64)

    monkeypatch.setattr(app_module, "extract_resnet_embedding", fake_embedding)
    monkeypatch.setattr(app_module, "DATASET_IMAGES_DIR", tmp_path)
    score, embedding, source = app_module.simulate_anomaly_score(_image(rng.integers(0, 256, (32, 32))))

    assert 0.0 < score < 1.0
    assert embedding is not None
    assert source == {"method": "isolation_forest", "reference_images": 10, "fallback_reason": None}


def test_fuzzy_label_is_highest_membership(app_module):
    """Regressão: a categoria saía de cortes fixos (0.34/0.67), ignorando as pertinências."""
    for step in range(101):
        result = app_module.fuzzy_anomaly(step / 100)
        assert result["memberships"][result["label"]] == max(result["memberships"].values())


def test_fuzzy_grade_is_monotonic_and_has_no_jumps(app_module):
    """O grau que entra no Módulo 2 não pode saltar na fronteira entre categorias."""
    grades = [app_module.fuzzy_anomaly(step / 1000)["grade"] for step in range(1001)]
    steps = [after - before for before, after in zip(grades, grades[1:])]

    assert grades[0] == 0.0 and grades[-1] == 1.0
    assert min(steps) >= -1e-9
    assert max(steps) < 0.01


def test_gradcam_reports_fallback(app_module, monkeypatch):
    """Quando a ResNet50 falha, o mapa artificial precisa ser identificado como tal."""
    import numpy as np

    def broken():
        raise app_module.ModelBackendError("backend indisponível")

    monkeypatch.setattr(app_module, "load_resnet50_backend", broken)
    heatmap, source = app_module.simulate_gradcam(_image(np.zeros((64, 64))))

    assert heatmap.size == (512, 512)
    assert source["method"] == "mapa_reserva"
    assert "backend indisponível" in source["fallback_reason"]


def test_gradcam_uses_logits_before_softmax(app_module, monkeypatch):
    """Na ResNet50 (média global + camada linear), o Grad-CAM do logit é ReLU(ativações x pesos da classe)."""
    import numpy as np

    tf = pytest.importorskip("tensorflow")
    model = tf.keras.applications.ResNet50(weights=None, include_top=True)
    outputs = [model.get_layer("conv5_block3_out").output, model.get_layer("avg_pool").output]
    grad_model = tf.keras.Model(model.input, outputs)
    monkeypatch.setattr(app_module, "load_resnet50_backend", lambda: (model, None, grad_model))

    image = _image(np.random.default_rng(0).integers(0, 256, (224, 224)))
    batch = app_module.image_to_resnet_batch(image)
    conv, _ = grad_model(batch)
    class_idx = int(np.argmax(model(batch)[0]))
    expected = np.maximum(conv[0].numpy() @ model.get_layer("predictions").get_weights()[0][:, class_idx], 0)

    np.testing.assert_allclose(app_module.compute_gradcam(image), expected / (expected.max() + 1e-8), atol=1e-3)


def test_scims_model_matches_known_rates(app_module):
    """AIS D tem teto: anda muito, mas quase não sobe de grau. A fusão sintética errava justamente isso."""
    d = app_module.predict_scims(asia="D", uems=45, lems=42, age=40, neuro_level="C6", days_since_trauma=14)
    a = app_module.predict_scims(asia="A", uems=50, lems=0, age=40, neuro_level="T4", days_since_trauma=14)

    assert d["melhora_ais"]["probability"] < 0.20 < 0.80 < d["marcha_150_pes"]["probability"]
    assert a["marcha_150_pes"]["probability"] < 0.20
    for outcome in d.values():
        assert 0 < outcome["probability"] < 1 and len(outcome["contributions"]) == 6


def test_scims_model_refuses_out_of_scope_patients(app_module):
    base = dict(asia="C", uems=25, lems=25, age=40, neuro_level="C6", days_since_trauma=30)
    assert app_module.predict_scims(**base)
    for change in ({"asia": "E"}, {"age": 15}, {"days_since_trauma": 0}):
        assert app_module.predict_scims(**(base | change)) is None
