import asyncio
import base64
import hashlib
import io
from contextlib import asynccontextmanager, nullcontext
from json import dumps
from random import Random

import aiohttp
import pytest
from khonliang_bus.context import _request_binding, _request_scope
from PIL import Image, ImageDraw

from researcher import ocr, photo
from researcher.ocr import OCRError, OCRStore


def vision_output():
    return {
        "description": {"people_count": 2, "approximate_ages": ["adult", "child"], "poses": ["seated"],
                        "setting": "painted backdrop", "objects": ["chair"]},
        "photo_format": {"format": "cabinet_card", "confidence": 0.9},
        "era_estimate": {"from_year": 1880, "to_year": 1905, "confidence": 0.9, "cues": ["mount"]},
        "text_regions": [],
    }


class FakeStore:
    def __init__(self, tmp_path):
        image = Image.new("RGB", (500, 320), "white")
        draw = ImageDraw.Draw(image)
        for top in (108, 122, 136):
            for left in range(55, 150, 9):
                draw.rectangle((left, top, left + 4, top + 7), fill="black")
        self.path = tmp_path / "synthetic.png"
        image.save(self.path)
        self.artifacts = {}
        self.projects = ["synthetic"]
        self.sensitivity = "private"
        self.location_result = None
        self.publish_error = None

    async def request(self, *, agent_id, operation, args, timeout):
        assert agent_id == "store-primary"
        not_found = {"error": {"code": "not_found", "message": "Synthetic record not found"}}
        if operation == "blob_metadata":
            if args["blob_id"] == "blob_bad":
                return {"result": not_found}
            return {"result": {"mime": "image/png", "sensitivity": self.sensitivity,
                               "registrations": [{"project": project} for project in self.projects]}}
        if operation == "blob_locate":
            if self.location_result is not None:
                return {"result": self.location_result}
            return {"result": {"path": str(self.path), "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest()}}
        if operation == "artifact_get":
            found = self.artifacts.get(args["id"])
            return {"result": {"text": found["content"][:args["max_chars"]]} if found else not_found}
        if operation == "artifact_create":
            if self.publish_error is not None:
                return {"result": {"error": {"code": self.publish_error, "message": "Store refused photo publication"}}}
            assert args["id"] not in self.artifacts
            self.artifacts[args["id"]] = args
            return {"result": {"id": args["id"], "document_id": "doc_leads", "version_id": "v_leads"}}
        if operation == "blob_search":
            assert args["metadata"] == {"collection": "synthetic-photos"}
            if "cursor" in args:
                assert args["cursor"] == "more"
                return {"result": {"hits": [{"blob_id": "blob_a"}, {"blob_id": "blob_b"}], "truncated": False}}
            return {"result": {"hits": [{"blob_id": "blob_a"}], "truncated": True, "next_cursor": "more"}}
        pytest.fail(f"Unexpected Store operation: {operation}")


@pytest.fixture
def backend(tmp_path, monkeypatch):
    store = FakeStore(tmp_path)
    calls = []
    output, tokens = vision_output(), {"logprob": -0.001}

    class Response:
        status = 200

        async def json(self):
            return self.body

    @asynccontextmanager
    async def post(session, url, *, json: dict, allow_redirects):
        assert url == "http://127.0.0.1:8790/v1/submit" and not allow_redirects
        assert json["mode"] == "sync" and json["queue"] == "default"
        assert json["requirements"] == {"locality_acceptable": ["gpu_local", "cpu_local", "gpu_remote"]}
        assert json["options"]["temperature"] == 0
        role = json["metadata"]["role"]
        if role != "describe_photo_studio":
            image = json["messages"][-1]["images"][0]
            with Image.open(io.BytesIO(base64.b64decode(image))) as sent:
                sent.load()
        calls.append(json)
        response = Response()
        if role == "describe_photo":
            assert json["format"]["additionalProperties"] is False
            result = {"text": dumps(output)}
        elif role == "describe_photo_studio":
            result = {"text": dumps(tokens.get("studio", {"name": None, "city": None, "address": None}))}
            if tokens.get("truncate_studio"):
                result["stop_reason"] = "length"
        else:
            assert json["model"] == "glm-ocr:q8_0" and json["logprobs"] and json["top_logprobs"] > 0
            assert json["timeout_s"] == 40 and session.timeout.total > json["timeout_s"]
            answer = tokens.get("answer", "Example Studio, Testville")
            result = {"text": answer, "logprobs": [{"token": answer, "logprob": tokens["logprob"]}]}
            if tokens.pop("truncate_next", False):
                result["stop_reason"] = "length"
            if remaining := tokens.get("repeat_remaining", 0):
                tokens["repeat_remaining"] = remaining - 1
                response.status = 502
                response.body = {"error": {"code": "dispatcher.engine_error", "message": "token repeat limit hit"}}
                yield response
                return
        response.body = {"locality": "gpu_local", "result": result}
        yield response

    monkeypatch.setattr(aiohttp.ClientSession, "post", post)
    service = photo.PhotoDescriber(OCRStore(store.request), config={
        "photo_description": {"timeout_s": 40},
        "ocr": {"enabled": True, "cache_dir": tmp_path / "ocr", "timeout_s": 10},
    })
    with _request_scope({"origin": "agent"}, from_websocket=True):
        yield store, calls, output, tokens, service


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["agent", "mcp", "unknown", None])
async def test_photo_origin_gates_cached_private_description(backend, origin):
    store, calls, _, _, service = backend
    assert "painted backdrop" in (await service.describe_photo("blob_a"))["prose"]

    token = _request_binding.set(None)
    try:
        with _request_scope({"origin": origin, "trace_id": "trace"}, from_websocket=True) if origin else nullcontext():
            private = await service.describe_photo("blob_a")
            store.sensitivity = "public"
            public = await service.describe_photo("blob_a")
    finally:
        _request_binding.reset(token)

    if origin == "agent":
        assert private["description"]["setting"] == "painted backdrop"
    else:
        assert private["redacted"] == "private" and private["blob_id"] == "blob_a"
        assert all(private[key] is None for key in ("prose", "description", "inscriptions", "studio"))
    assert public["description"]["setting"] == "painted backdrop"
    assert len(calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(("location", "code"), [
    ({"path": None}, "forbidden"),
    ({}, "forbidden"),
    ({"error": {"code": "not_found", "message": "No such blob"}}, "not_found"),
    ({"error": {"code": "forbidden", "message": "Blob is not accessible"}}, "forbidden"),
])
async def test_photo_reports_unavailable_location_in_single_and_batch_requests(backend, location, code):
    store, calls, _, _, service = backend
    store.sensitivity = "public"
    store.location_result = location
    with _request_scope({"origin": "mcp"}, from_websocket=True):
        result = await service.describe_photo("blob_a")
        batch = await service.describe_photos(blob_ids=["blob_a"])
    assert result["error"]["code"] == batch["results"][0]["error"]["code"] == code
    assert batch["results"][0]["status"] == "error"
    assert not calls and not store.artifacts


@pytest.mark.asyncio
@pytest.mark.parametrize(("origin", "code"), [("mcp", "forbidden"), ("agent", "forbidden"), ("mcp", "unavailable")])
async def test_photo_keeps_public_description_only_on_untrusted_write_denial(backend, origin, code):
    store, _, _, _, service = backend
    store.sensitivity = "public"
    store.publish_error = code
    with _request_scope({"origin": origin}, from_websocket=True):
        if origin == "mcp" and code == "forbidden":
            result = await service.describe_photo("blob_a")
            assert result["persisted"] is False and result["artifacts"] == []
            assert result["description"]["setting"] == "painted backdrop"
            assert "painted backdrop" in result["prose"]
        else:
            with pytest.raises(OCRError, match="Store refused photo publication"):
                await service.describe_photo("blob_a")
    assert not store.artifacts


@pytest.mark.asyncio
async def test_reviewable_leads_publish_separately_and_resume(backend):
    store, calls, output, _, service = backend
    output["photo_format"]["confidence"] = 0.4
    result = await service.describe_photo("blob_a")
    assert result["photo_format"]["needs_review"] and not result["era_estimate"]["needs_review"]
    assert result["needs_review"] and result["inferred"]
    assert result["description"] == {**output["description"], "inferred": True}
    assert set(result["description"]) == {"people_count", "approximate_ages", "poses", "setting", "objects", "inferred"}
    saved = next(iter(store.artifacts.values()))
    assert saved["kind"] == "photo_description" and saved["document"]["source_locator"].startswith("blob_a#photo-description-")
    assert saved["metadata"]["source_blob"] == "blob_a" and saved["metadata"]["sensitivity"] == "private"
    assert "painted backdrop" in saved["content"] and '"inferred": true' in saved["content"]
    store.projects.append("another")
    resumed = await service.describe_photo("blob_a")
    assert resumed["description"] == result["description"]
    assert [(item["project"], item["status"]) for item in resumed["artifacts"]] == [
        ("synthetic", "skipped"), ("another", "created"),
    ]
    assert len(calls) == 1
    alternative = await service.describe_photo("blob_a", prompt_profile="general", model="qwen3.5:9b")
    assert alternative["status"] == "created" and len(calls) == 2
    assert len({row["document"]["source_locator"] for row in store.artifacts.values()}) == 2


@pytest.mark.asyncio
async def test_rotation_keeps_legacy_recipe_at_zero_and_rotates_preview(backend):
    store, calls, _, _, service = backend
    recipe = hashlib.sha256(dumps([
        photo._PHOTO_RECIPE_VERSION, "blob_a", "gemma4:12b", "historical:5", "yxyx", 8192, "private",
    ]).encode()).hexdigest()[:24]
    legacy_id = "photo_" + hashlib.sha256(f"synthetic\0{recipe}".encode()).hexdigest()[:32]
    original = await service.describe_photo("blob_a")
    zero = await service.describe_photo("blob_a", rotation=0)
    rotated = await service.describe_photo("blob_a", rotation=90)

    assert original["artifacts"][0]["artifact_id"] == zero["artifacts"][0]["artifact_id"] == legacy_id
    assert zero["status"] == "skipped" and zero["prose"] == original["prose"]
    assert rotated["artifacts"][0]["artifact_id"] != legacy_id
    assert len(calls) == 2
    encoded = calls[1]["messages"][0]["images"][0]
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as preview:
        assert preview.size == (320, 500)
        assert preview.getpixel((208, 57))[0] < 20  # source mark at (57, 111) turned clockwise
        assert preview.getpixel((111, 443))[0] > 240
    assert len(store.artifacts) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["identity", "interval", "confidence"])
async def test_rejects_invalid_structured_output_without_publishing(backend, fault):
    store, _, output, _, service = backend
    if fault == "identity":
        output["description"]["identity"] = "Invented Name"
    elif fault == "interval":
        output["era_estimate"]["to_year"] = 1850
    else:
        output["photo_format"]["confidence"] = 1.1
    with pytest.raises(OCRError, match="did not satisfy"):
        await service.describe_photo("blob_a")
    assert not store.artifacts


@pytest.mark.asyncio
async def test_inscription_uses_existing_ocr_and_validates_studio(backend):
    _, calls, output, tokens, service = backend
    output["text_regions"] = [{"box": [320, 90, 455, 350], "kind": "studio_imprint"}]
    tokens["answer"] = "Éxample Studio, ½ King\nSt.\nTESTVILLE\u0301"
    tokens["studio"] = {"name": "Example Studio", "city": "testville", "address": "½ king st."}
    result = await service.describe_photo("blob_a")
    inscription, = result["inscriptions"]
    assert inscription["text"] == "Éxample Studio, ½ King\nSt.\nTESTVILLE\u0301"
    assert inscription["box"] == [90, 320, 350, 455]
    assert inscription["confidence"] > 0.99 and inscription["inferred"]
    assert not result["needs_review"] and not inscription["needs_review"]
    assert result["studio"] == {
        "name": "Éxample Studio", "city": "TESTVILLE\u0301", "address": "½ King\nSt.",
        "inferred": True, "needs_review": False, "provenance": "imprint_ocr",
    }
    assert "Studio imprint: Éxample Studio, TESTVILLE\u0301, ½ King\nSt." in result["prose"]
    assert "[top, left, bottom, right]" in calls[0]["messages"][0]["content"]

    output["text_regions"][0]["kind"] = "handwriting"
    result = await service.describe_photo("blob_b")
    assert result["needs_review"] and result["inscriptions"][0]["needs_review"]
    assert result["studio"]["name"] is None and result["studio"]["provenance"] is None
    tokens["studio"] = {"name": "Example Studio", "city": "Test", "address": "2 King St."}
    tokens["logprob"] = -0.5
    # A changed crop avoids the existing cached OCR record.
    output["text_regions"] = [{"box": [310, 70, 450, 360], "kind": "studio_imprint"}]
    result = await service.describe_photo("blob_c")
    assert result["inscriptions"][0]["confidence"] < 0.7 and result["needs_review"]
    assert result["studio"]["name"] == "Éxample Studio" and result["studio"]["needs_review"]
    assert result["studio"]["city"] is None and result["studio"]["address"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("imprint", "candidate", "name"), [
    ("PHOTOGRAPHIE\nVON\nH. SCHÜNEMANN", "photographie von h. schunemann", "H. SCHÜNEMANN"),
    ("Photograph by M. O’Néill", "photograph by m. o’neill", "M. O’Néill"),
    ("Photography of J. Évans", "photography of J. Evans", "J. Évans"),
    ("Atelier d’Émile", "atelier d’Emile", "Émile"),
    ("Studio of J. Évans — Photographer.", "studio of j. evans — photographer.", "J. Évans"),
    ("Photographer De Vries", "photographer de vries", "De Vries"),
    ("Fotograf von Bergen", "fotograf von bergen", "von Bergen"),
    ("Photographie Von Bergen", "photographie von bergen", "Von Bergen"),
    ("PHOTOGRAPHIE VON Bergen", "photographie von bergen", "VON Bergen"),
    ("Atelier Müller", "atelier muller", "Atelier Müller"),
    ("Studio Müller", "studio muller", "Studio Müller"),
    ("Atelier De Vries", "atelier de vries", "Atelier De Vries"),
    ("S. Müller, Fotograf", "s. muller, fotograf", "S. Müller"),
    ("S. Müller — Photographe", "s. muller — photographe", "S. Müller"),
    ("Photographie von", "photographie von", None),
])
async def test_studio_name_omits_boilerplate_but_preserves_ocr_spelling(backend, imprint, candidate, name):
    _, _, output, tokens, service = backend
    output["text_regions"] = [{"box": [320, 90, 455, 350], "kind": "studio_imprint"}]
    tokens.update(answer=imprint, studio={"name": candidate, "city": None, "address": None})

    result = await service.describe_photo("blob_a")

    assert result["studio"]["name"] == name
    assert result["studio"]["provenance"] == ("imprint_ocr" if name else None)
    assert result["inscriptions"][0]["text"] == imprint


@pytest.mark.asyncio
async def test_truncated_studio_attribution_keeps_imprint_text(backend):
    _, _, output, tokens, service = backend
    output["text_regions"] = [{"box": [320, 90, 455, 350], "kind": "studio_imprint"}]
    tokens.update(studio={"name": "Example Studio", "city": "Testville", "address": None}, truncate_studio=True)

    result = await service.describe_photo("blob_a")

    assert result["inscriptions"][0]["text"] == "Example Studio, Testville"
    assert result["studio"]["name"] is None and result["studio"]["provenance"] is None
    assert result["studio"]["needs_review"]
    assert result["studio"]["review_reason"] == "Studio attribution did not finish."
    assert result["needs_review"] and result["status"] == "created"


@pytest.mark.asyncio
async def test_qwen_retains_horizontal_first_box_order(backend):
    _, calls, output, _, service = backend
    output["text_regions"] = [{"box": [90, 320, 350, 455], "kind": "studio_imprint"}]
    result = await service.describe_photo("blob_a", model="qwen3.5:9b")
    inscription, = result["inscriptions"]
    assert inscription["box"] == [90, 320, 350, 455]
    assert inscription["text"] == "Example Studio, Testville"
    assert "[left, top, right, bottom]" in calls[0]["messages"][0]["content"]


@pytest.mark.asyncio
async def test_box_order_override_updates_prompt_and_bypasses_a_saved_recipe(backend, tmp_path):
    store, calls, output, _, original = backend
    output["text_regions"] = [{"box": [320, 90, 455, 350], "kind": "studio_imprint"}]
    old = await original.describe_photo("blob_a")
    service = photo.PhotoDescriber(OCRStore(store.request), config={
        "photo_description": {"timeout_s": 40, "box_order": {"gemma4:12b": "xyxy"}},
        "model_num_ctx": {"gemma4:12b": 12288},
        "ocr": {"enabled": True, "cache_dir": tmp_path / "ocr"},
    })
    output["text_regions"][0]["box"] = [90, 320, 350, 455]
    result = await service.describe_photo("blob_a")
    assert result["status"] == "created"
    assert result["artifacts"][0]["artifact_id"] != old["artifacts"][0]["artifact_id"]
    assert result["inscriptions"][0]["box"] == [90, 320, 350, 455]
    first, second = (call for call in calls if call["metadata"]["role"] == "describe_photo")
    assert "[left, top, right, bottom]" in second["messages"][0]["content"]
    assert first["options"]["num_ctx"] == 8192 and second["options"]["num_ctx"] == 12288


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["truncated", "repeat_limit"])
async def test_runaway_inscription_keeps_the_photo_and_other_text(backend, failure):
    store, calls, output, tokens, service = backend
    with Image.open(store.path) as image:
        draw = ImageDraw.Draw(image)
        for top in (108, 122, 136, 150):
            for left in range(275, 370, 9):
                draw.rectangle((left, top, left + 4, top + 7), fill="black")
        image.save(store.path)
    output["text_regions"] = [
        {"kind": "handwriting", "box": [300, 90, 470, 320]},
        {"kind": "studio_imprint", "box": [275, 500, 570, 810]},
    ]
    if failure == "truncated":
        tokens["truncate_next"] = True
    else:
        tokens["repeat_remaining"] = 2

    result = await service.describe_photo("blob_a")

    first, second = result["inscriptions"]
    assert first["text"] is None and first["needs_review"]
    assert first["review_reason"] == "OCR runaway/truncated"
    assert second["text"] == "Example Studio, Testville"
    assert result["needs_review"] and result["description"]["people_count"] == 2
    assert result["status"] == "created"
    budgets = [call["options"]["num_predict"] for call in calls
               if call["metadata"]["role"] == "describe_photo_inscription"]
    assert 0 < budgets[0] < budgets[-1] <= 512


def test_margin_finds_address_separate_from_the_logo():
    image = Image.new("L", (500, 400), "white")
    draw = ImageDraw.Draw(image)
    for offset in (70, 345):
        for x in range(offset, offset + 50, 9):
            draw.rectangle((x, 366, x + 4, 373), fill=0)
    logo, address = photo._margin_regions(image)
    assert logo[0] <= 140 < logo[2] < 500
    assert 500 < address[0] <= 690 < address[2]


def test_inscription_crop_keeps_edge_letters_outside_vision_box():
    image = Image.new("RGB", (1000, 400), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((648, 330, 659, 350), fill="black")
    draw.rectangle((887, 330, 907, 350), fill="black")

    crop = photo._inscription_crop(image, (570, 760, 844, 910))

    assert crop is not None
    with Image.open(io.BytesIO(crop)) as captured:
        columns, _ = captured.convert("L").point(lambda value: 255 if value < 128 else 0).getprojection()
    assert sum(ink and (x == 0 or not columns[x - 1]) for x, ink in enumerate(columns)) == 2


def test_high_entropy_photo_crop_fits_dispatcher_request_limit():
    width, height = 1780, 1480
    image = Image.frombytes("RGB", (width, height), Random(17).randbytes(width * height * 3))
    image_field = photo._encode_local_jpeg(image)
    request = dumps({"format": photo._VISION_SCHEMA, "messages": [{"images": [image_field]}]})
    assert len(request.encode()) < 1024 * 1024


@pytest.mark.asyncio
async def test_empty_markdown_fence_is_not_a_photo_inscription(backend):
    _, _, output, tokens, service = backend
    output["text_regions"] = [{"box": [320, 90, 455, 350], "kind": "studio_imprint"}]
    tokens["answer"] = "```markdown\n\n```"
    result = await service.describe_photo("blob_a")
    inscription, = result["inscriptions"]
    assert inscription["text"] is None and inscription["confidence"] is None
    assert inscription["needs_review"] and result["needs_review"]
    assert "No legible text" in inscription["review_reason"]
    assert "```" not in result["prose"]


@pytest.mark.asyncio
@pytest.mark.parametrize("config", [{"enabled": False}, {"enabled": True, "allowed_roots": "invalid"}])
async def test_disabled_or_invalid_ocr_does_not_stop_visual_description(backend, config):
    store, calls, output, _, _ = backend
    output["text_regions"] = [{"box": [320, 90, 455, 350], "kind": "studio_imprint"}]
    service = photo.PhotoDescriber(OCRStore(store.request), config={"ocr": config})
    result = await service.describe_photo("blob_a")
    assert result["description"]["people_count"] == 2
    assert result["inscriptions"] == [] and result["needs_review"]
    expected = "invalid" if config["enabled"] else "disabled"
    assert expected in result["inscription_review_reason"]
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_photo_cannot_dispatch_while_ocr_holds_slot(backend, monkeypatch):
    _, calls, _, _, service = backend
    attempted = asyncio.Event()

    @asynccontextmanager
    async def observed_slot():
        attempted.set()
        async with ocr._ollama_slot():
            yield

    monkeypatch.setattr(photo, "_ollama_slot", observed_slot)
    async with ocr._ollama_slot():
        task = asyncio.create_task(service.describe_photo("blob_a"))
        await asyncio.wait_for(attempted.wait(), 3)
        assert not calls
    result = await asyncio.wait_for(task, 3)
    assert result["status"] == "created" and len(calls) == 1


@pytest.mark.asyncio
async def test_batch_resumes_and_reports_each_error(backend):
    _, calls, _, _, service = backend
    first = await service.describe_photos(blob_ids=["blob_a", "blob_bad", "blob_b"])
    assert [row["status"] for row in first["results"]] == ["created", "error", "created"]
    assert first["results"][1]["blob_id"] == "blob_bad"
    second = await service.describe_photos(collection="synthetic-photos")
    assert [(row["blob_id"], row["status"]) for row in second["results"]] == [
        ("blob_a", "skipped"), ("blob_b", "skipped"),
    ]
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_cloud_aliases_and_unknown_models_never_dispatch(backend):
    store, calls, _, _, _ = backend
    store.sensitivity = "public"
    service = photo.PhotoDescriber(OCRStore(store.request), config={"photo_description": {
        "local_models": ["verified-vision", "example:10b-cloud", "example:cloud"],
        "public_cloud_models": ["externally-hosted"], "allow_public_cloud": True,
    }})
    for model in ("example:10b-cloud", "example:cloud", "externally-hosted"):
        with pytest.raises(ValueError, match="Cloud transport is not available"):
            await service.describe_photo("blob_a", model=model)
    with pytest.raises(ValueError, match="trusted local vision allowlist"):
        await service.describe_photo("blob_a", model="unverified-model")
    assert not calls
    await service.describe_photo("blob_a", model="verified-vision")
    assert calls[0]["model"] == "verified-vision"
