import pandas as pd
import pytest

from src.feature_engineering.feature_mapper import FeatureMapper, missing_model_columns


@pytest.fixture
def mapper():
    return FeatureMapper()


def test_unsw_columns_are_mapped(mapper):
    df = pd.DataFrame(columns=["dur", "proto", "spkts", "dpkts", "sbytes", "dbytes"])
    report = mapper.validate(df)
    assert report.ok
    assert report.mapped["sbytes"] == "src_bytes"


def test_messy_names_are_normalised(mapper):
    df = pd.DataFrame(columns=[" Source IP", "Destination_Port", "Duration", "Protocol",
                               "spkts", "dpkts", "sbytes", "dbytes"])
    report = mapper.validate(df)
    assert report.mapped[" Source IP"] == "src_ip"
    assert report.mapped["Destination_Port"] == "dst_port"


def test_missing_required_is_reported(mapper):
    report = mapper.validate(pd.DataFrame(columns=["dur", "proto"]))
    assert not report.ok
    assert "src_bytes" in report.missing_required


def test_duplicate_targets_fail_validation(mapper):
    df = pd.DataFrame(columns=["dur", "duration", "proto", "spkts", "dpkts", "sbytes", "dbytes"])
    report = mapper.validate(df)
    assert not report.ok
    assert "flow_duration" in report.duplicate_targets


def test_standard_view_does_not_change_input(mapper):
    df = pd.DataFrame({"dur": [1.0], "sbytes": [10]})
    view = mapper.standard_view(df)
    assert list(view.columns) == ["flow_duration", "src_bytes"]
    assert list(df.columns) == ["dur", "sbytes"]


def test_missing_model_columns():
    df = pd.DataFrame(columns=["dur", "proto"])
    assert missing_model_columns(df, ["dur", "proto", "sttl"]) == ["sttl"]