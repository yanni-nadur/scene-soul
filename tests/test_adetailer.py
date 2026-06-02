from backend.adetailer import (
    build_adetailer_alwayson_scripts,
    extract_adetailer_from_info,
)


def test_adetailer_disabled_returns_none():
    assert build_adetailer_alwayson_scripts(enabled=False) is None


def test_adetailer_includes_expression_tags():
    payload = build_adetailer_alwayson_scripts(
        enabled=True,
        expression_tags=["smiling", "blush"],
    )
    assert payload is not None
    args = payload["ADetailer"]["args"]
    face_cfg = args[2]
    assert face_cfg["ad_model"] == "face_yolov8s.pt"
    assert "detailed eyes" in face_cfg["ad_prompt"]
    assert "smiling" in face_cfg["ad_prompt"]
    assert "blush" in face_cfg["ad_prompt"]


def test_extract_adetailer_from_info():
    info = {
        "extra_generation_params": {
            "ADetailer model": "face_yolov8s.pt",
            "ADetailer prompt": "detailed eyes",
            "ADetailer version": "25.3.0",
        }
    }
    parsed = extract_adetailer_from_info(info)
    assert parsed is not None
    assert parsed["model"] == "face_yolov8s.pt"


def test_extract_adetailer_missing():
    assert extract_adetailer_from_info({}) is None
