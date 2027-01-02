import base64
import hashlib
import io
from contextlib import asynccontextmanager
from json import dumps
from types import SimpleNamespace

import aiohttp
import pytest
from khonliang_bus.context import _request_scope
from PIL import Image, ImageDraw

from researcher.ocr import OCR, OCRStore, OCRError
from researcher.triage import BlobClassifier, Labels, plan_for_labels


_LABELS = {
    "content": "photo_mount_back", "orientation": 0, "rotated_text_regions": False,
    "margin_notes": False, "tables_or_forms": False, "typeface": "roman", "text_density": "sparse",
    "confidence": "high",
}


@pytest.fixture
def backend(tmp_path, monkeypatch):
    path = tmp_path / "sample.jpg"
    image = Image.new("RGB", (1600, 800), "white")
    ImageDraw.Draw(image).rectangle((400, 100, 1000, 700), fill="black")
    exif = image.getexif()
    exif[274] = 6
    image.save(path, exif=exif)
    calls, dispatch, artifacts = [], [], []
    output = {key: value for key, value in _LABELS.items() if key != "orientation"}
    state = {"path": path, "output": {**output, "text_top": "top"}, "sensitivity": "public", "pairs": iter(())}

    async def request(*, agent_id, operation, args, timeout):
        assert agent_id == "store-primary"
        calls.append((operation, dict(args)))
        if operation == "blob_metadata":
            result = {"mime": "image/jpeg", "sensitivity": state["sensitivity"],
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        elif operation == "blob_locate":
            result = state.get("location_result", {"path": str(path)})
        elif operation == "artifact_list":
            items = [item for item in reversed(artifacts) if all(
                item["metadata"].get(key) == value for key, value in args["metadata"].items()
            )]
            result = {"artifacts": items[:args["limit"]]}
        elif operation == "artifact_get":
            result = {"text": artifacts[int(args["id"])]["content"]}
        elif operation == "artifact_create":
            if code := state.get("publish_error"):
                result = {"error": {"code": code, "message": "Store refused triage publication"}}
            else:
                result = {"id": str(len(artifacts)), **args}
                artifacts.append(result)
        elif operation == "blob_search":
            result = ({"hits": [{"blob_id": "b"}, {"blob_id": "a"}], "truncated": False}
                      if "cursor" in args else {"hits": [{"blob_id": "a"}], "truncated": True,
                                               "next_cursor": "more"})
        else:
            raise AssertionError(operation)
        return {"result": result}

    @asynccontextmanager
    async def post(session, url, *, json, allow_redirects):
        assert url == "http://127.0.0.1:8790/v1/submit" and not allow_redirects
        dispatch.append(json)

        async def response():
            role = json["metadata"]["role"]
            if role == "classify_blob_orientation":
                scores = next(state["pairs"])
                result = {"image_1_score": scores[0], "image_2_score": scores[1]} if scores else {}
            else:
                result = state["output"]
            return {"locality": "gpu_local", "result": {"text": dumps(result)}}

        yield SimpleNamespace(status=200, json=response)

    monkeypatch.setattr(aiohttp.ClientSession, "post", post)
    config = {"dispatch": {"locality_acceptable": ["gpu_local"]}, "model_num_ctx": {"gemma4:12b": 6144},
              "ocr": {"model": "glm-ocr:custom"}, "photo_description": {"model": "qwen3.5:9b"}}
    store = OCRStore(request)
    return BlobClassifier(store, config=config), store, config, state, calls, dispatch, artifacts


@pytest.mark.parametrize(("content", "steps"), [
    ("printed_text", ["ocr"]), ("handwritten_text", ["ocr"]), ("mixed_text", ["ocr"]),
    ("photograph", ["describe_photo"]), ("photo_mount_back", ["ocr", "describe_photo"]),
    ("map_or_drawing", []), ("blank", []), ("other", []),
])
def test_plan_for_each_content(content, steps):
    labels = Labels(**{**_LABELS, "content": content, "orientation": 0})
    expected_models = {"ocr": "configured-ocr", "describe_photo": "configured-vision"}
    plan, models, review = plan_for_labels(labels, ocr_model="configured-ocr", photo_model="configured-vision")
    assert plan == [{"step": step, "model": expected_models[step]} for step in steps]
    assert models == [expected_models[step] for step in steps]
    assert review is False


def test_plan_orders_rotation_and_flags_marginalia_fraktur_and_other_angles():
    labels = Labels(**{**_LABELS, "orientation": 90, "typeface": "fraktur",
                      "margin_notes": True, "rotated_text_regions": True})
    plan, models, review = plan_for_labels(labels, ocr_model="same", photo_model="same")
    assert plan == [
        {"step": "rotate", "degrees": 90},
        {"step": "ocr", "model": "same", "fraktur": True, "marginalia": True},
        {"step": "describe_photo", "model": "same"},
        {"step": "rotated_region_ocr", "recommendation_only": True},
    ]
    assert models == ["same"] and review
    uncertain_blank = Labels(**{**_LABELS, "content": "blank", "confidence": "low"})
    assert plan_for_labels(uncertain_blank, ocr_model="ocr", photo_model="vision") == ([], [], True)


@pytest.mark.asyncio
async def test_dispatch_schema_oriented_thumbnail_and_durable_cache(backend):
    classifier, store, config, state, calls, dispatch, artifacts = backend
    first = await classifier.classify_blob("a")
    assert first["aspect_ratio"] == 0.5 and first["cached"] is False
    request, = dispatch
    assert request["model"] == first["model"] == "gemma4:12b"
    assert request["requirements"] == {"locality_acceptable": ["gpu_local"]}
    assert request["options"]["num_ctx"] == 6144
    schema = request["format"]
    assert set(schema["required"]) == set(state["output"]) and schema["additionalProperties"] is False
    assert schema["properties"]["text_top"]["enum"] == ["top", "right", "bottom", "left", "unclear"]
    assert "orientation" not in schema["properties"]
    assert schema["properties"]["margin_notes"]["type"] == "boolean"
    with Image.open(io.BytesIO(base64.b64decode(request["messages"][-1]["images"][0]))) as thumbnail:
        assert thumbnail.size == (512, 1024) and thumbnail.format == "JPEG"
    assert first["models_needed"] == ["glm-ocr:custom", "qwen3.5:9b"]

    restarted = BlobClassifier(store, config={**config, "ocr": {"model": "glm-ocr:updated"}})
    calls.clear()
    cached = await restarted.classify_blob("a")
    assert cached["labels"] == first["labels"] and cached["cached"] is True
    assert cached["models_needed"] == ["glm-ocr:updated", "qwen3.5:9b"]
    assert [operation for operation, _ in calls] == ["blob_metadata", "artifact_list", "artifact_get"]
    assert len(dispatch) == len(artifacts) == 1

    state["output"]["text_top"] = "bottom"
    refreshed = await restarted.classify_blob("a", force=True)
    assert refreshed["labels"]["orientation"] == 180 and refreshed["cached"] is False
    assert (await restarted.classify_blob("a")) == {**refreshed, "cached": True}
    other_model = await restarted.classify_blob("a", "qwen3.5:9b")
    assert other_model["cached"] is False and other_model["model"] == "qwen3.5:9b"
    assert len(dispatch) == len(artifacts) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(("location", "code"), [
    ({"path": None}, "forbidden"),
    ({}, "forbidden"),
    ({"error": {"code": "not_found", "message": "No such blob"}}, "not_found"),
    ({"error": {"code": "forbidden", "message": "Blob is not accessible"}}, "forbidden"),
])
async def test_triage_returns_location_error_without_classifying(backend, location, code):
    classifier, _, _, state, _, dispatch, artifacts = backend
    state["location_result"] = location
    with _request_scope({"origin": "mcp"}, from_websocket=True):
        result = await classifier.classify_blob("a")
    assert result["error"]["code"] == code
    assert not dispatch and not artifacts


@pytest.mark.asyncio
@pytest.mark.parametrize(("origin", "code"), [("mcp", "forbidden"), ("agent", "forbidden"), ("mcp", "unavailable")])
async def test_triage_keeps_public_labels_only_on_untrusted_write_denial(backend, origin, code):
    classifier, _, _, state, _, _, artifacts = backend
    state["publish_error"] = code
    with _request_scope({"origin": origin}, from_websocket=True):
        if origin == "mcp" and code == "forbidden":
            result = await classifier.classify_blob("a")
            assert result["persisted"] is False and result["cached"] is False
            assert result["labels"] == _LABELS
            assert [step["step"] for step in result["plan"]] == ["ocr", "describe_photo"]
        else:
            with pytest.raises(OCRError, match="Store refused triage publication"):
                await classifier.classify_blob("a")
    assert not artifacts


@pytest.mark.asyncio
async def test_near_uniform_blank_skips_dispatch(backend):
    classifier, _, _, state, _, dispatch, _ = backend
    image = Image.new("RGB", (500, 800), "wheat")
    ImageDraw.Draw(image).point((4, 9), fill="black")
    image.save(state["path"])
    result = await classifier.classify_blob("a")
    assert result["labels"] == {**_LABELS, "content": "blank", "orientation": 0, "typeface": "none",
                                "text_density": "none"}
    assert result["plan"] == result["models_needed"] == []
    assert not dispatch


@pytest.mark.asyncio
async def test_small_connected_pencil_mark_is_not_blank(backend):
    classifier, _, _, state, _, dispatch, _ = backend
    image = Image.new("RGB", (768, 1024), "wheat")
    draw = ImageDraw.Draw(image)
    draw.line((660, 960, 665, 956, 665, 964), fill="#a5967d", width=2)
    draw.arc((668, 956, 674, 964), 0, 350, fill="#a5967d", width=2)
    image.save(state["path"], quality=94)
    result = await classifier.classify_blob("a")
    assert result["labels"]["content"] == "photo_mount_back"
    assert len(dispatch) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [True, "90", "up"])
async def test_invalid_text_top_is_not_cached(backend, value):
    classifier, _, _, state, _, _, artifacts = backend
    state["output"]["text_top"] = value
    with pytest.raises(OCRError, match="triage schema"):
        await classifier.classify_blob("a")
    assert not artifacts


@pytest.mark.asyncio
@pytest.mark.parametrize(("text_top", "orientation", "review"), [
    ("top", 0, False), ("right", 270, True), ("bottom", 180, False), ("left", 90, True), ("unclear", 0, True),
])
async def test_cardinal_mapping_when_ocr_disabled(backend, text_top, orientation, review):
    classifier, _, _, state, _, dispatch, _ = backend
    state["output"].update(content="printed_text", text_top=text_top)
    result = await classifier.classify_blob("a")
    assert result["labels"]["orientation"] == result["model_rotation"] == orientation
    assert result["needs_review"] is review
    assert result["orientation_method"] == "model" and result["orientation_scores"] == {}
    assert len(dispatch) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("content", "text_top", "forward", "reverse", "expected_scores", "review"), [
    ("photograph", "right", (97, 3), (3, 97), {"90": 0.97, "270": 0.03}, True),
    ("photograph", "left", (53, 47), (47, 53), {"90": 0.53, "270": 0.47}, True),
    ("map_or_drawing", "left", (100, 0), (51, 49), {"90": 0.745, "270": 0.255}, True),
    ("other", "left", (97, 3), (3, 97), {"90": 0.97, "270": 0.03}, False),
])
async def test_pairwise_probes_both_orders_and_caches_review(
    backend, content, text_top, forward, reverse, expected_scores, review,
):
    classifier, _, _, state, _, dispatch, _ = backend
    state["output"].update(content=content, text_top=text_top)
    state["pairs"] = iter((forward, reverse))
    result = await classifier.classify_blob("a")
    assert result["labels"]["orientation"] == 90
    assert result["model_rotation"] == (270 if text_top == "right" else 90)
    assert result["orientation_method"] == "probe_pairwise"
    assert result["orientation_scores"] == expected_scores
    assert result["needs_review"] is review
    assert [p["metadata"]["role"] for p in dispatch[1:]] == ["classify_blob_orientation"] * 2
    assert (await classifier.classify_blob("a")) == {**result, "cached": True}
    assert len(dispatch) == 3


@pytest.mark.asyncio
async def test_incomplete_pairwise_scores_preserve_initial_direction_for_review(backend):
    classifier, _, _, state, _, _, _ = backend
    state["output"].update(content="other", text_top="right")
    state["pairs"] = iter(((97, 3), None))
    result = await classifier.classify_blob("a")
    assert result["labels"]["orientation"] == result["model_rotation"] == 270
    assert result["orientation_scores"] == {} and result["needs_review"]


@pytest.mark.asyncio
async def test_probe_ocr_compares_both_crops_using_configured_model(backend, monkeypatch):
    _, store, config, state, _, dispatch, _ = backend
    classifier = BlobClassifier(store, config={**config, "ocr": {**config["ocr"], "enabled": True}})
    state["output"].update(content="handwritten_text", text_top="left")
    recognized = []

    async def recognize(self, data, mode, rotation):
        recognized.append((self.model, mode, rotation))
        with Image.open(io.BytesIO(data)) as crop:
            assert crop.size == (192, 384)
        text, confidence = ("These are the words that the upright crop recognized in the text", 0.88)
        if rotation == 90:
            text, confidence = ("I", 0.99)
        return "key", {"confidence": confidence, "text": text}, False

    monkeypatch.setattr(OCR, "_recognize", recognize)
    result = await classifier.classify_blob("a")
    assert recognized == [("glm-ocr:custom", "text", 90), ("glm-ocr:custom", "text", 270)]
    assert result["labels"]["orientation"] == 270 and result["model_rotation"] == 90 and result["needs_review"]
    assert result["orientation_method"] == "probe_ocr"
    assert result["orientation_scores"]["90"] < 0.1
    assert result["orientation_scores"]["270"] == 0.88
    assert len(dispatch) == 1


@pytest.mark.asyncio
async def test_cloud_ocr_is_not_used_as_a_probe(backend):
    _, store, config, state, _, dispatch, _ = backend
    classifier = BlobClassifier(store, config={**config, "ocr": {"enabled": True, "model": "example:cloud"}})
    state["output"].update(content="printed_text", text_top="right")
    result = await classifier.classify_blob("a")
    assert result["labels"]["orientation"] == 270 and result["needs_review"]
    assert result["orientation_scores"] == {} and len(dispatch) == 1


@pytest.mark.asyncio
async def test_allowlist_rejects_nonvision_model_even_if_configured_for_photo(backend):
    _, store, _, _, calls, dispatch, _ = backend
    classifier = BlobClassifier(store, config={"triage": {"model": "glm-ocr:q8_0"},
                                               "photo_description": {"local_models": ["glm-ocr:q8_0"]}})
    with pytest.raises(ValueError, match="vision allowlist"):
        await classifier.classify_blob("a")
    assert not calls and not dispatch


@pytest.mark.asyncio
async def test_private_origin_cannot_read_cached_result(backend):
    classifier, _, _, state, calls, dispatch, _ = backend
    state["sensitivity"] = "private"
    with _request_scope({"origin": "agent"}, from_websocket=True):
        assert (await classifier.classify_blob("a"))["labels"] == _LABELS
    calls.clear()
    redacted = await classifier.classify_blob("a")
    assert redacted == {"blob_id": "a", "sensitivity": "private", "redacted": "private"}
    assert calls == [("blob_metadata", {"blob_id": "a"})] and len(dispatch) == 1


@pytest.mark.asyncio
async def test_batch_paginates_and_summarizes_distinct_blobs(backend):
    classifier, _, _, state, calls, _, _ = backend
    state["output"]["text_top"] = "bottom"
    report = await classifier.classify_blobs(project="project", collection="collection")
    assert [row["blob_id"] for row in report["results"]] == ["a", "b"]
    assert report["summary"] == {"content": {"photo_mount_back": 2}, "orientation": {180: 2},
                                 "typeface": {"roman": 2},
                                 "models_needed": {"glm-ocr:custom": 2, "qwen3.5:9b": 2},
                                 "steps": {"rotate": 2, "ocr": 2, "describe_photo": 2}}
    searches = [args for operation, args in calls if operation == "blob_search"]
    initial = {"project": "project", "metadata": {"collection": "collection"}, "limit": 100,
               "sensitivity": "public"}
    assert searches == [initial, {**initial, "cursor": "more"}]
