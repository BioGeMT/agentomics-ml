import re

import pytest

from agentomics.agents.steps.model_architecture import validate_and_normalize_architecture


@pytest.mark.parametrize(("text", "expected"), [
    (
        "ensemble(random_forest, hybrid(mlp, ensemble(svm, hybrid(cnn, ensemble(linear, hybrid(rnn, gnn))))))",
        "ensemble(random_forest, hybrid(mlp, ensemble(svm, hybrid(cnn, ensemble(linear, hybrid(rnn, gnn))))))",
    ),
    ("Ensemble( CNN ,mlp)", "ensemble(cnn, mlp)"),
    ("ensemble(cnn, mlp,)", "ensemble(cnn, mlp)"),
    ("  Transformer  ", "transformer"),
])
def test_validate_and_normalize_architecture_returns_lowercase_canonical_notation(text, expected):
    assert validate_and_normalize_architecture(text) == expected


@pytest.mark.parametrize(("text", "problem"), [
    ("ensemble(xgboost, cnn)", "'xgboost' is not a family or a composition with at least 2 members"),
    ("Stacking(cnn, mlp)", "'stacking(cnn, mlp)' is not a family or a composition with at least 2 members"),
    ("cnn(mlp, rnn)", "'cnn(mlp, rnn)' is not a family or a composition with at least 2 members"),
    ("ensemble(cnn)", "'ensemble(cnn)' is not a family or a composition with at least 2 members"),
    ("hybrid(cnn, hybrid())", "'hybrid()' is not a family or a composition with at least 2 members"),
    ("ensemble(cnn, mlp). Done", "'ensemble(cnn, mlp).done' is not a family or a composition with at least 2 members"),
    ("random-forest", "'random - forest' is not a family or a composition with at least 2 members"),
    ("ensemble(cnn, mlp", "Invalid syntax"),
    ("ensemble(cnn mlp)", "Invalid syntax"),
    ("", "Invalid syntax"),
])
def test_validate_and_normalize_architecture_rejects_invalid_notation(text, problem):
    with pytest.raises(ValueError, match=re.escape(problem)):
        validate_and_normalize_architecture(text)
