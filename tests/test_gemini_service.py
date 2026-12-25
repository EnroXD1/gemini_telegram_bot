import asyncio
import base64
import gc
import json as jsonlib
import tracemalloc
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from bot.gemini import (
    GeminiRequestError,
    GeminiService,
    ModelSelectionError,
    ModelSwitchNotice,
    _build_openrouter_media_body,
)
from bot.models import ConversationMessage, GeminiResult, MediaPayload, PromptBundle


class FakeInteractions:
    def __init__(self, responses: list[object]) -> None:
        self.responses = responses
        self.calls: list[dict[str, object]] = []

    async def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeModels:
    def __init__(self, responses: list[object] | None = None) -> None:
        self.responses = responses or []
        self.calls: list[dict[str, object]] = []

    async def generate_content(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeClient:
    def __init__(
        self,
        interaction_responses: list[object],
        model_responses: list[object] | None = None,
    ) -> None:
        self.aio = SimpleNamespace(
            interactions=FakeInteractions(interaction_responses),
            models=FakeModels(model_responses),
        )


class FakeOpenRouterResponse:
    def __init__(
        self,
        payload: dict[str, object],
        *,
        error_code: int | None = None,
        error_message: str | None = None,
    ) -> None:
        self.payload = payload
        self.error_code = error_code
        self.error_message = error_message

    def raise_for_status(self) -> None:
        if self.error_code is not None:
            raise FakeHttpError(self.error_code, self.error_message)

    def json(self) -> dict[str, object]:
        return self.payload


class FakeOpenRouterClient:
    def __init__(self, responses: list[FakeOpenRouterResponse]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.streamed: list[bool] = []
        self.stream_chunk_sizes: list[int] = []

    async def post(
        self,
        url: str,
        *,
        json: dict[str, object] | None = None,
        content=None,
        headers: dict[str, str] | None = None,
    ) -> FakeOpenRouterResponse:
        is_streamed = content is not None
        self.streamed.append(is_streamed)
        if is_streamed:
            chunks = [chunk async for chunk in content]
            self.stream_chunk_sizes.append(max(map(len, chunks), default=0))
            raw_body = b"".join(chunks)
            if headers and "Content-Length" in headers:
                assert len(raw_body) == int(headers["Content-Length"])
            payload = jsonlib.loads(raw_body)
        else:
            assert json is not None
            payload = json
        self.calls.append((url, payload))
        return self.responses.pop(0)


class FakeHttpError(RuntimeError):
    def __init__(self, code: int, message: str | None = None) -> None:
        super().__init__(message or f"HTTP {code}")
        self.code = code


class ContextError(RuntimeError):
    code = 404


class LocationError(RuntimeError):
    code = 400


def make_service(
    responses: list[object], model_responses: list[object] | None = None
) -> GeminiService:
    service = GeminiService.__new__(GeminiService)
    service._settings = SimpleNamespace(
        ai_provider="google",
        gemini_store_interactions=True,
        gemini_model="gemini-test",
        gemini_system_prompt="system",
        gemini_temperature=0.5,
        gemini_max_output_tokens=100,
        ai_max_continuations=2,
        gemini_timeout_seconds=2.0,
        gemini_retry_attempts=1,
    )
    service._client = FakeClient(responses, model_responses)
    service._openrouter_client = None
    service._groq_client = None
    service._semaphore = asyncio.Semaphore(1)
    service._interactions_available = True
    service._provider = "google"
    service._model = "gemini-test"
    return service


def make_openrouter_service(response_text: str) -> GeminiService:
    service = GeminiService.__new__(GeminiService)
    service._settings = SimpleNamespace(
        ai_provider="openrouter",
        openrouter_model="google/gemini-3.5-flash",
        gemini_system_prompt="system",
        gemini_temperature=0.5,
        gemini_max_output_tokens=100,
        gemini_timeout_seconds=2.0,
        gemini_retry_attempts=1,
        groq_model="llama-3.1-8b-instant",
        groq_max_output_tokens=256,
    )
    service._client = None
    service._openrouter_client = FakeOpenRouterClient(
        [
            FakeOpenRouterResponse(
                {"choices": [{"message": {"content": response_text}}]}
            )
        ]
    )
    service._groq_client = None
    service._semaphore = asyncio.Semaphore(1)
    service._interactions_available = False
    service._provider = "openrouter"
    service._model = "google/gemini-3.5-flash"
    return service


class GeminiServiceTests(unittest.IsolatedAsyncioTestCase):
    @patch("bot.gemini.genai.Client")
    def test_vertex_express_client(self, client_factory) -> None:
        settings = SimpleNamespace(
            ai_provider="google",
            gemini_api_key="AQ.test-key",
            gemini_vertex_ai=True,
            max_concurrent_requests=1,
        )

        service = GeminiService(settings)

        client_factory.assert_called_once()
        client_kwargs = client_factory.call_args.kwargs
        self.assertEqual(client_kwargs["api_key"], "AQ.test-key")
        self.assertTrue(client_kwargs["vertexai"])
        self.assertEqual(
            client_kwargs["http_options"].retry_options.attempts, 1
        )
        self.assertEqual(
            client_kwargs["http_options"].retry_options.http_status_codes,
            [418],
        )
        self.assertFalse(service._interactions_available)

    async def test_openrouter_text_request(self) -> None:
        service = make_openrouter_service("ответ OpenRouter")

        result = await service.generate(PromptBundle(prompt="вопрос"), None)

        self.assertEqual(result.text, "ответ OpenRouter")
        self.assertIsNone(result.interaction_id)
        self.assertEqual(result.provider, "openrouter")
        url, payload = service._openrouter_client.calls[0]
        self.assertEqual(url, "chat/completions")
        self.assertEqual(payload["model"], "google/gemini-3.5-flash")
        self.assertEqual(payload["messages"][1]["content"], "вопрос")
        self.assertEqual(service._openrouter_client.streamed, [False])

    async def test_openrouter_continues_response_stopped_by_token_limit(self) -> None:
        service = make_openrouter_service("unused")
        service._openrouter_client = FakeOpenRouterClient(
            [
                FakeOpenRouterResponse(
                    {
                        "model": "free/model-a",
                        "choices": [
                            {
                                "finish_reason": "length",
                                "message": {"content": "Начало подробного ответа."},
                            }
                        ],
                    }
                ),
                FakeOpenRouterResponse(
                    {
                        "model": "free/model-b",
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {"content": "Окончание ответа."},
                            }
                        ],
                    }
                ),
            ]
        )

        result = await service.generate(PromptBundle(prompt="реши всё"), None)

        self.assertEqual(
            result.text, "Начало подробного ответа.\n\nОкончание ответа."
        )
        self.assertFalse(result.truncated)
        self.assertEqual(len(service._openrouter_client.calls), 2)
        continuation_messages = service._openrouter_client.calls[1][1]["messages"]
        self.assertEqual(continuation_messages[-2]["role"], "assistant")
        self.assertEqual(
            continuation_messages[-2]["content"], "Начало подробного ответа."
        )
        self.assertIn("Не повторяй", continuation_messages[-1]["content"])

    async def test_openrouter_marks_response_after_continuations_are_exhausted(
        self,
    ) -> None:
        service = make_openrouter_service("unused")
        service._settings.ai_max_continuations = 1
        service._openrouter_client = FakeOpenRouterClient(
            [
                FakeOpenRouterResponse(
                    {
                        "choices": [
                            {
                                "finish_reason": "length",
                                "message": {"content": "Первая часть"},
                            }
                        ]
                    }
                ),
                FakeOpenRouterResponse(
                    {
                        "choices": [
                            {
                                "finish_reason": "length",
                                "message": {"content": "Вторая часть"},
                            }
                        ]
                    }
                ),
            ]
        )

        result = await service.generate(PromptBundle(prompt="длинный ответ"), None)

        self.assertTrue(result.truncated)
        self.assertIn("Первая часть\n\nВторая часть", result.text)
        self.assertIn("достиг лимита", result.text)
        self.assertEqual(len(service._openrouter_client.calls), 2)

    async def test_openrouter_continues_partial_provider_error(self) -> None:
        service = make_openrouter_service("unused")
        service._settings.ai_max_continuations = 1
        service._openrouter_client = FakeOpenRouterClient(
            [
                FakeOpenRouterResponse(
                    {
                        "choices": [
                            {
                                "finish_reason": "provider_error",
                                "message": {"content": "Уцелевшая часть"},
                            }
                        ]
                    }
                ),
                FakeOpenRouterResponse(
                    {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {"content": "Продолжение"},
                            }
                        ]
                    }
                ),
            ]
        )

        result = await service.generate(PromptBundle(prompt="вопрос"), None)

        self.assertEqual(result.text, "Уцелевшая часть\n\nПродолжение")
        self.assertFalse(result.truncated)

    async def test_openrouter_multimodal_request(self) -> None:
        service = make_openrouter_service("мультимодальный ответ")
        bundle = PromptBundle(
            prompt="проанализируй всё",
            media=(
                MediaPayload("фото", "image", "image/jpeg", b"image"),
                MediaPayload("голос", "audio", "audio/ogg", b"audio"),
                MediaPayload("кружок", "video", "video/mp4", b"video"),
                MediaPayload("PDF", "document", "application/pdf", b"pdf"),
            ),
        )

        result = await service.generate(bundle, "old-google-context")

        self.assertEqual(result.text, "мультимодальный ответ")
        self.assertTrue(result.context_was_reset)
        content = service._openrouter_client.calls[0][1]["messages"][1]["content"]
        typed_parts = {part["type"]: part for part in content if part["type"] != "text"}
        self.assertTrue(
            typed_parts["image_url"]["image_url"]["url"].startswith(
                "data:image/jpeg;base64,"
            )
        )
        self.assertEqual(typed_parts["input_audio"]["input_audio"]["format"], "ogg")
        self.assertTrue(
            typed_parts["video_url"]["video_url"]["url"].startswith(
                "data:video/mp4;base64,"
            )
        )
        self.assertTrue(
            typed_parts["file"]["file"]["file_data"].startswith(
                "data:application/pdf;base64,"
            )
        )

    async def test_openrouter_includes_local_history(self) -> None:
        service = make_openrouter_service("новый ответ")
        history = (
            ConversationMessage(role="user", content="старый вопрос"),
            ConversationMessage(role="assistant", content="старый ответ"),
        )

        await service.generate(
            PromptBundle(prompt="новый вопрос"), None, history=history
        )

        messages = service._openrouter_client.calls[0][1]["messages"]
        self.assertEqual(
            [item["role"] for item in messages],
            ["system", "user", "assistant", "user"],
        )
        self.assertEqual(messages[1]["content"], "старый вопрос")
        self.assertEqual(messages[2]["content"], "старый ответ")

    async def test_openrouter_limit_switches_text_request_to_groq(self) -> None:
        service = make_openrouter_service("unused")
        service._openrouter_client = FakeOpenRouterClient(
            [FakeOpenRouterResponse({}, error_code=429)]
        )
        service._groq_client = FakeOpenRouterClient(
            [
                FakeOpenRouterResponse(
                    {"choices": [{"message": {"content": "ответ Groq"}}]}
                )
            ]
        )
        switches: list[ModelSwitchNotice] = []

        async def on_fallback(notice: ModelSwitchNotice) -> None:
            switches.append(notice)

        result = await service.generate(
            PromptBundle(prompt="вопрос"), None, on_fallback=on_fallback
        )

        self.assertEqual(result.text, "ответ Groq")
        self.assertEqual(result.provider, "groq")
        self.assertEqual(len(switches), 1)
        self.assertEqual(switches[0].source_provider, "openrouter")
        self.assertEqual(switches[0].target_provider, "groq")
        self.assertEqual(switches[0].target_model, "llama-3.1-8b-instant")
        self.assertEqual(switches[0].reason, "limit")
        _, payload = service._groq_client.calls[0]
        self.assertEqual(payload["model"], "llama-3.1-8b-instant")
        self.assertEqual(payload["max_completion_tokens"], 256)

    async def test_openrouter_safety_router_switches_text_request_to_groq(
        self,
    ) -> None:
        service = make_openrouter_service("unused")
        service._openrouter_client = FakeOpenRouterClient(
            [
                FakeOpenRouterResponse(
                    {
                        "model": "nvidia/nemotron-3.5-content-safety:free",
                        "choices": [
                            {
                                "message": {
                                    "content": (
                                        "User Safety: unsafe\n"
                                        "Response Safety: safe\n"
                                        "Safety Categories: Profanity"
                                    )
                                }
                            }
                        ],
                    }
                )
            ]
        )
        service._groq_client = FakeOpenRouterClient(
            [
                FakeOpenRouterResponse(
                    {"choices": [{"message": {"content": "нормальный ответ Groq"}}]}
                )
            ]
        )
        switches: list[ModelSwitchNotice] = []

        async def on_fallback(notice: ModelSwitchNotice) -> None:
            switches.append(notice)

        result = await service.generate(
            PromptBundle(prompt="вопрос"), None, on_fallback=on_fallback
        )

        self.assertEqual(result.text, "нормальный ответ Groq")
        self.assertEqual(result.provider, "groq")
        self.assertEqual(len(switches), 1)
        self.assertEqual(switches[0].reason, "blocked")
        self.assertEqual(switches[0].target_provider, "groq")

    async def test_openrouter_request_blocked_error_can_switch_to_groq(self) -> None:
        service = make_openrouter_service("unused")
        service._openrouter_client = FakeOpenRouterClient(
            [
                FakeOpenRouterResponse(
                    {},
                    error_code=400,
                    error_message="request blocked by provider safety policy",
                )
            ]
        )
        service._groq_client = FakeOpenRouterClient(
            [
                FakeOpenRouterResponse(
                    {"choices": [{"message": {"content": "ответ после блокировки"}}]}
                )
            ]
        )
        switches: list[ModelSwitchNotice] = []

        async def on_fallback(notice: ModelSwitchNotice) -> None:
            switches.append(notice)

        result = await service.generate(
            PromptBundle(prompt="вопрос"), None, on_fallback=on_fallback
        )

        self.assertEqual(result.text, "ответ после блокировки")
        self.assertEqual(result.provider, "groq")
        self.assertEqual(switches[0].reason, "blocked")

    async def test_openrouter_keeps_normal_explanation_of_blocked_request(self) -> None:
        explanation = (
            "Request blocked означает, что провайдер отклонил запрос "
            "встроенным фильтром безопасности."
        )
        service = make_openrouter_service(explanation)

        result = await service.generate(
            PromptBundle(prompt="Что означает request blocked?"), None
        )

        self.assertEqual(result.text, explanation)
        self.assertEqual(result.provider, "openrouter")

    async def test_openrouter_402_can_switch_to_free_model_without_balance(self) -> None:
        service = make_openrouter_service("unused")
        service._settings.openrouter_fallback_models = (
            "nvidia/nemotron-3.5-lightning:free",
        )
        service._openrouter_client = FakeOpenRouterClient(
            [
                FakeOpenRouterResponse({}, error_code=402),
                FakeOpenRouterResponse(
                    {"choices": [{"message": {"content": "бесплатный ответ"}}]}
                ),
            ]
        )

        result = await service.generate(PromptBundle(prompt="вопрос"), None)

        self.assertEqual(result.text, "бесплатный ответ")
        self.assertEqual(
            [payload["model"] for _, payload in service._openrouter_client.calls],
            [
                "google/gemini-3.5-flash",
                "nvidia/nemotron-3.5-lightning:free",
            ],
        )

    async def test_openrouter_404_skips_removed_model_and_starts_cooldown(
        self,
    ) -> None:
        service = make_openrouter_service("unused")
        service._provider = "openrouter"
        service._model = "openai/gpt-oss-20b:free"
        service._settings.openrouter_model = "openai/gpt-oss-20b:free"
        service._settings.openrouter_fallback_models = (
            "nvidia/nemotron-3.5-lightning:free",
        )
        service._settings.ai_fallback_cooldown_seconds = 600.0
        service._openrouter_client = FakeOpenRouterClient(
            [
                FakeOpenRouterResponse({}, error_code=404),
                FakeOpenRouterResponse(
                    {"choices": [{"message": {"content": "первый ответ"}}]}
                ),
                FakeOpenRouterResponse(
                    {"choices": [{"message": {"content": "второй ответ"}}]}
                ),
            ]
        )

        first = await service.generate(PromptBundle(prompt="вопрос"), None)
        second = await service.generate(PromptBundle(prompt="ещё вопрос"), None)

        self.assertEqual(first.text, "первый ответ")
        self.assertEqual(second.text, "второй ответ")
        self.assertEqual(
            [payload["model"] for _, payload in service._openrouter_client.calls],
            [
                "openai/gpt-oss-20b:free",
                "nvidia/nemotron-3.5-lightning:free",
                "nvidia/nemotron-3.5-lightning:free",
            ],
        )

    async def test_configured_free_models_are_added_to_fallback_pool(self) -> None:
        service = make_openrouter_service("unused")
        service._settings.openrouter_fallback_models = (
            "nvidia/nemotron-3.5-lightning:free",
            "openrouter/free",
        )
        service._settings.groq_fallback_models = (
            "openai/gpt-oss-20b",
            "llama-3.3-70b-versatile",
        )
        service._groq_client = FakeOpenRouterClient([])

        routes = service._candidate_routes(PromptBundle(prompt="вопрос"))

        self.assertEqual(
            [(route.provider, route.model) for route in routes],
            [
                ("openrouter", "google/gemini-3.5-flash"),
                ("openrouter", "nvidia/nemotron-3.5-lightning:free"),
                ("openrouter", "openrouter/free"),
                ("groq", "llama-3.1-8b-instant"),
                ("groq", "openai/gpt-oss-20b"),
                ("groq", "llama-3.3-70b-versatile"),
            ],
        )

        media_routes = service._candidate_routes(
            PromptBundle(
                prompt="опиши",
                media=(MediaPayload("фото", "image", "image/jpeg", b"image"),),
            )
        )
        self.assertEqual(
            [(route.provider, route.model) for route in media_routes],
            [
                ("openrouter", "google/gemini-3.5-flash"),
                ("openrouter", "openrouter/free"),
                ("groq", "qwen/qwen3.8-27b"),
            ],
        )

    async def test_dynamic_openrouter_free_accepts_media(self) -> None:
        service = make_openrouter_service("ответ OpenRouter")
        service._provider = "openrouter"
        service._model = "openrouter/free"
        bundle = PromptBundle(
            prompt="опиши видео",
            media=(MediaPayload("видео", "video", "video/mp4", b"video"),),
        )

        result = await service.generate(bundle, None)

        self.assertEqual(result.text, "ответ OpenRouter")
        self.assertEqual(result.provider, "openrouter")
        request = service._openrouter_client.calls[0][1]
        content = request["messages"][-1]["content"]
        self.assertTrue(any(part["type"] == "video_url" for part in content))
        self.assertEqual(service._openrouter_client.streamed, [True])

    async def test_large_openrouter_media_body_has_bounded_peak_memory(self) -> None:
        raw_media = b"x" * (2 * 1024 * 1024)
        bundle = PromptBundle(
            prompt="опиши видео",
            media=(
                MediaPayload("видео", "video", "video/mp4", raw_media),
            ),
        )
        body = _build_openrouter_media_body(
            bundle,
            (),
            system_instruction="system",
            model="openrouter/free",
            temperature=0.5,
            max_tokens=100,
            combined_text="",
        )

        tracemalloc.start()
        total_bytes = 0
        max_chunk_bytes = 0
        async for chunk in body:
            total_bytes += len(chunk)
            max_chunk_bytes = max(max_chunk_bytes, len(chunk))
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        self.assertEqual(total_bytes, body.content_length)
        self.assertLessEqual(max_chunk_bytes, 64 * 1024)
        self.assertLess(peak_bytes, 2 * 1024 * 1024)

    async def test_httpx_sends_streamed_media_with_content_length(self) -> None:
        captured: dict[str, object] = {}

        async def handler(request: httpx.Request) -> httpx.Response:
            raw_body = await request.aread()
            captured["length"] = len(raw_body)
            captured["header"] = request.headers.get("content-length")
            captured["payload"] = jsonlib.loads(raw_body)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "готово"}}]},
            )

        service = make_openrouter_service("unused")
        client = httpx.AsyncClient(
            base_url="https://openrouter.test/",
            transport=httpx.MockTransport(handler),
        )
        service._openrouter_client = client
        bundle = PromptBundle(
            prompt="опиши видео",
            media=(MediaPayload("видео", "video", "video/mp4", b"video"),),
        )
        try:
            result = await service.generate(bundle, None)
        finally:
            await client.aclose()

        self.assertEqual(result.text, "готово")
        self.assertEqual(captured["header"], str(captured["length"]))
        payload = captured["payload"]
        self.assertEqual(payload["model"], "google/gemini-3.5-flash")

    async def test_openrouter_media_continuation_is_streamed_again(self) -> None:
        service = make_openrouter_service("unused")
        service._settings.ai_max_continuations = 2
        service._openrouter_client = FakeOpenRouterClient(
            [
                FakeOpenRouterResponse(
                    {
                        "choices": [
                            {
                                "finish_reason": "length",
                                "message": {"content": "первая часть"},
                            }
                        ]
                    }
                ),
                FakeOpenRouterResponse(
                    {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {"content": "вторая часть"},
                            }
                        ]
                    }
                ),
            ]
        )
        bundle = PromptBundle(
            prompt="опиши видео",
            media=(MediaPayload("видео", "video", "video/mp4", b"video"),),
        )

        result = await service.generate(bundle, None)

        self.assertEqual(result.text, "первая часть\n\nвторая часть")
        self.assertEqual(service._openrouter_client.streamed, [True, True])
        second_messages = service._openrouter_client.calls[1][1]["messages"]
        self.assertEqual(second_messages[-2]["role"], "assistant")
        self.assertEqual(second_messages[-2]["content"], "первая часть")

    async def test_large_media_quota_fallback_stays_within_memory_budget(self) -> None:
        streamed_bytes = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal streamed_bytes
            async for chunk in request.stream:
                streamed_bytes += len(chunk)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "готово"}}]},
            )

        service = make_service([FakeHttpError(429)])
        service._settings.openrouter_model = "openrouter/free"
        service._settings.openrouter_fallback_models = ()
        client = httpx.AsyncClient(
            base_url="https://openrouter.test/",
            transport=httpx.MockTransport(handler),
        )
        service._openrouter_client = client
        raw_media = b"x" * 5_738_236
        bundle = PromptBundle(
            prompt="опиши видео",
            media=(
                MediaPayload("видео", "video", "video/mp4", raw_media),
            ),
        )

        tracemalloc.start()
        try:
            result = await service.generate(bundle, None)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
            await client.aclose()

        self.assertEqual(result.text, "готово")
        self.assertEqual(len(service._client.aio.interactions.calls), 1)
        self.assertGreater(streamed_bytes, len(raw_media))
        self.assertLess(peak_bytes, 25 * 1024 * 1024)

    async def test_media_routes_are_serialized(self) -> None:
        service = make_openrouter_service("unused")
        active = 0
        max_active = 0

        async def fake_generate_route(
            route,
            bundle,
            previous_interaction_id,
            history,
            *,
            is_fallback,
        ) -> GeminiResult:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.01)
            active -= 1
            return GeminiResult(
                text="готово",
                interaction_id=None,
                context_was_reset=False,
                provider=route.provider,
            )

        service._generate_route = fake_generate_route
        bundle = PromptBundle(
            prompt="опиши",
            media=(MediaPayload("фото", "image", "image/jpeg", b"image"),),
        )

        await asyncio.gather(
            service.generate(bundle, None),
            service.generate(bundle, None),
        )

        self.assertEqual(max_active, 1)

    async def test_media_fallback_releases_failed_route_traceback(self) -> None:
        class ProviderBuffer:
            pass

        service = make_openrouter_service("unused")
        service._settings.openrouter_fallback_models = ("openrouter/free",)
        references: list[weakref.ReferenceType[ProviderBuffer]] = []
        calls = 0

        async def fake_generate_route(
            route,
            bundle,
            previous_interaction_id,
            history,
            *,
            is_fallback,
        ) -> GeminiResult:
            nonlocal calls
            calls += 1
            if calls == 1:
                provider_buffer = ProviderBuffer()
                references.append(weakref.ref(provider_buffer))
                raise GeminiRequestError(
                    "первая модель недоступна",
                    provider=route.provider,
                    fallback_allowed=True,
                )
            return GeminiResult(
                text="резервный ответ",
                interaction_id=None,
                context_was_reset=False,
                provider=route.provider,
            )

        service._generate_route = fake_generate_route
        bundle = PromptBundle(
            prompt="опиши",
            media=(MediaPayload("фото", "image", "image/jpeg", b"image"),),
        )

        result = await service.generate(bundle, None)
        gc.collect()

        self.assertEqual(result.text, "резервный ответ")
        self.assertEqual(calls, 2)
        self.assertIsNone(references[0]())

    async def test_google_limit_switches_to_openrouter_and_starts_cooldown(self) -> None:
        service = make_service([FakeHttpError(429)])
        service._settings.openrouter_model = "openrouter/fallback-model"
        service._settings.ai_fallback_cooldown_seconds = 600.0
        service._openrouter_client = FakeOpenRouterClient(
            [
                FakeOpenRouterResponse(
                    {"choices": [{"message": {"content": "первый резерв"}}]}
                ),
                FakeOpenRouterResponse(
                    {"choices": [{"message": {"content": "второй резерв"}}]}
                ),
            ]
        )
        switches: list[ModelSwitchNotice] = []

        async def on_fallback(notice: ModelSwitchNotice) -> None:
            switches.append(notice)

        first = await service.generate(
            PromptBundle(prompt="первый вопрос"),
            None,
            on_fallback=on_fallback,
        )
        second = await service.generate(
            PromptBundle(prompt="второй вопрос"),
            None,
            on_fallback=on_fallback,
        )

        self.assertEqual(first.text, "первый резерв")
        self.assertEqual(second.text, "второй резерв")
        self.assertEqual(first.provider, "openrouter")
        self.assertEqual(len(service._client.aio.interactions.calls), 1)
        self.assertEqual(len(service._openrouter_client.calls), 2)
        self.assertEqual(len(switches), 1)
        self.assertTrue(all(item.reason == "limit" for item in switches))
        self.assertTrue(
            all(item.target_provider == "openrouter" for item in switches)
        )

    async def test_google_quota_error_is_not_retried_by_service(self) -> None:
        service = make_service(
            [FakeHttpError(429), SimpleNamespace(id="unused", output_text="unused")]
        )
        service._settings.gemini_retry_attempts = 3

        with self.assertRaises(GeminiRequestError):
            await service.generate(PromptBundle(prompt="вопрос"), None)

        self.assertEqual(len(service._client.aio.interactions.calls), 1)

    async def test_openrouter_quota_error_is_not_retried_by_service(self) -> None:
        service = make_openrouter_service("unused")
        service._settings.gemini_retry_attempts = 3
        service._openrouter_client = FakeOpenRouterClient(
            [
                FakeOpenRouterResponse({}, error_code=429),
                FakeOpenRouterResponse(
                    {"choices": [{"message": {"content": "unused"}}]}
                ),
            ]
        )

        with self.assertRaises(GeminiRequestError):
            await service.generate(PromptBundle(prompt="вопрос"), None)

        self.assertEqual(len(service._openrouter_client.calls), 1)

    async def test_owner_selection_can_use_groq_as_primary(self) -> None:
        service = make_openrouter_service("unused")
        service._groq_client = FakeOpenRouterClient(
            [
                FakeOpenRouterResponse(
                    {"choices": [{"message": {"content": "прямой ответ Groq"}}]}
                )
            ]
        )
        service._settings.groq_model = "llama-3.1-8b-instant"

        provider, model = service.select_model("groq")
        result = await service.generate(PromptBundle(prompt="вопрос"), None)

        self.assertEqual((provider, model), ("groq", "llama-3.1-8b-instant"))
        self.assertEqual(result.text, "прямой ответ Groq")
        self.assertEqual(result.provider, "groq")
        _, payload = service._groq_client.calls[0]
        self.assertEqual(payload["model"], "llama-3.1-8b-instant")

    async def test_selected_groq_limit_switches_to_openrouter(self) -> None:
        service = make_openrouter_service("unused")
        service._settings.gemini_retry_attempts = 3
        service._groq_client = FakeOpenRouterClient(
            [
                FakeOpenRouterResponse({}, error_code=429),
                FakeOpenRouterResponse(
                    {"choices": [{"message": {"content": "unused"}}]}
                ),
            ]
        )
        service._openrouter_client = FakeOpenRouterClient(
            [
                FakeOpenRouterResponse(
                    {"choices": [{"message": {"content": "ответ OpenRouter"}}]}
                )
            ]
        )
        service.select_model("groq")
        switches: list[ModelSwitchNotice] = []

        async def on_fallback(notice: ModelSwitchNotice) -> None:
            switches.append(notice)

        result = await service.generate(
            PromptBundle(prompt="вопрос"), None, on_fallback=on_fallback
        )

        self.assertEqual(result.text, "ответ OpenRouter")
        self.assertEqual(result.provider, "openrouter")
        self.assertEqual(len(switches), 1)
        self.assertEqual(switches[0].source_provider, "groq")
        self.assertEqual(switches[0].target_provider, "openrouter")
        self.assertEqual(len(service._groq_client.calls), 1)

    async def test_groq_primary_continues_truncated_response(self) -> None:
        service = make_openrouter_service("unused")
        service._groq_client = FakeOpenRouterClient(
            [
                FakeOpenRouterResponse(
                    {
                        "choices": [
                            {
                                "finish_reason": "length",
                                "message": {"content": "Часть Groq"},
                            }
                        ]
                    }
                ),
                FakeOpenRouterResponse(
                    {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {"content": "Финал Groq"},
                            }
                        ]
                    }
                ),
            ]
        )
        service._settings.groq_model = "llama-3.1-8b-instant"
        service.select_model("groq")

        result = await service.generate(PromptBundle(prompt="вопрос"), None)

        self.assertEqual(result.text, "Часть Groq\n\nФинал Groq")
        self.assertFalse(result.truncated)
        self.assertEqual(len(service._groq_client.calls), 2)

    async def test_unconfigured_provider_cannot_be_selected(self) -> None:
        service = make_openrouter_service("unused")

        with self.assertRaises(ModelSelectionError):
            service.select_model("groq")

    async def test_multimodal_limit_does_not_use_text_only_groq(self) -> None:
        service = make_openrouter_service("unused")
        service._settings.groq_vision_model = ""
        service._openrouter_client = FakeOpenRouterClient(
            [FakeOpenRouterResponse({}, error_code=429)]
        )
        service._groq_client = FakeOpenRouterClient(
            [
                FakeOpenRouterResponse(
                    {"choices": [{"message": {"content": "не должен вызываться"}}]}
                )
            ]
        )
        bundle = PromptBundle(
            prompt="опиши",
            media=(MediaPayload("фото", "image", "image/jpeg", b"image"),),
        )

        with self.assertRaises(GeminiRequestError) as raised:
            await service.generate(bundle, None)

        self.assertEqual(service._groq_client.calls, [])
        self.assertEqual(raised.exception.delete_after_seconds, 20.0)

    def groq_vision_service(self, *responses):
        service = make_openrouter_service("резерв")
        service._settings.groq_model = "openai/gpt-oss-20b"
        service._groq_client = FakeOpenRouterClient(list(responses) or [
            FakeOpenRouterResponse({
                "model": "qwen/qwen3.8-27b",
                "choices": [{"message": {"content": "Решение $x=2$"}}],
            })
        ])
        service.select_model("groq")
        return service

    async def test_groq_photo_uses_vision_not_selected_text_model(self):
        service = self.groq_vision_service()
        bundle = PromptBundle("Реши", (MediaPayload("фото", "image", "image/png", b"png"),))
        history = (ConversationMessage("user", "Предыдущий вопрос"),)
        result = await service.generate(bundle, None, history=history)
        self.assertEqual(result.provider, "groq")
        self.assertEqual(result.model, "qwen/qwen3.8-27b")
        self.assertEqual(service.current_model, "openai/gpt-oss-20b")
        self.assertEqual(service._openrouter_client.calls, [])
        _, payload = service._groq_client.calls[0]
        self.assertEqual(payload["model"], "qwen/qwen3.8-27b")
        self.assertEqual(payload["messages"][1]["content"], "Предыдущий вопрос")
        content = payload["messages"][-1]["content"]
        self.assertEqual(content[1]["image_url"]["url"], "data:image/png;base64,cG5n")
        self.assertEqual(content[-1]["text"], "Реши")
        self.assertEqual(payload["max_completion_tokens"], 256)
        self.assertEqual(payload["reasoning_effort"], "none")
        self.assertNotIn("max_tokens", payload)
        self.assertEqual(service._groq_client.streamed, [True])
        self.assertIn(("groq", "qwen/qwen3.8-27b"), service.configured_routes())

    async def test_groq_vision_works_when_automatic_fallback_is_disabled(self):
        service = self.groq_vision_service()
        service._settings.ai_auto_fallback_enabled = False
        bundle = PromptBundle("Реши", (MediaPayload("фото", "image", "image/jpeg", b"img"),))
        result = await service.generate(bundle, None)
        self.assertEqual(result.provider, "groq")
        self.assertEqual(service._openrouter_client.calls, [])

    async def test_groq_text_stays_on_selected_model_and_uses_plain_json(self):
        service = self.groq_vision_service()
        await service.generate(PromptBundle("Текст без фото"), None)
        self.assertEqual(service._groq_client.calls[0][1]["model"], "openai/gpt-oss-20b")
        self.assertEqual(service._groq_client.streamed, [False])

    async def test_groq_vision_does_not_participate_when_groq_fallback_disabled(self):
        service = self.groq_vision_service()
        service.select_model("openrouter")
        service._settings.groq_fallback_enabled = False
        self.assertFalse(any(provider == "groq" for provider, _ in
                             service.effective_routes(media=True)))

    async def test_openrouter_image_failure_falls_back_to_groq_vision(self):
        service = self.groq_vision_service()
        service.select_model("openrouter")
        service._openrouter_client = FakeOpenRouterClient([
            FakeOpenRouterResponse({}, error_code=429)
        ])
        bundle = PromptBundle("Реши", (MediaPayload("фото", "image", "image/jpeg", b"img"),))
        result = await service.generate(bundle, None)
        self.assertEqual(result.provider, "groq")
        self.assertEqual(service._groq_client.calls[0][1]["model"], "qwen/qwen3.8-27b")

    async def test_groq_vision_503_cools_down_and_next_photo_skips_network_attempt(self):
        service = self.groq_vision_service(FakeOpenRouterResponse({}, error_code=503))
        service._openrouter_client = FakeOpenRouterClient([
            FakeOpenRouterResponse({"choices": [{"message": {"content": "резерв"}}]}),
            FakeOpenRouterResponse({"choices": [{"message": {"content": "резерв 2"}}]}),
        ])
        bundle = PromptBundle("Реши", (MediaPayload("фото", "image", "image/jpeg", b"img"),))
        self.assertEqual((await service.generate(bundle, None)).provider, "openrouter")
        self.assertEqual((await service.generate(bundle, None)).provider, "openrouter")
        self.assertEqual(len(service._groq_client.calls), 1)
        self.assertGreater(service.cooldown_remaining("groq", "qwen/qwen3.8-27b"), 0)
        self.assertEqual(service.cooldown_remaining("groq", "openai/gpt-oss-20b"), 0)

    async def test_groq_unsupported_media_are_forwarded_without_dropping_items(self):
        image = MediaPayload("фото", "image", "image/jpeg", b"img")
        for media in (
            (image,) * 4,
            (image, MediaPayload("голос", "audio", "audio/ogg", b"audio")),
            (MediaPayload("PDF", "document", "application/pdf", b"pdf"),),
            (MediaPayload("видео", "video", "video/mp4", b"video"),),
            (MediaPayload("SVG", "image", "image/svg+xml", b"svg"),),
        ):
            with self.subTest(media=media):
                service = self.groq_vision_service()
                result = await service.generate(PromptBundle("разбери", media), None)
                self.assertEqual(result.provider, "openrouter")
                self.assertEqual(service._groq_client.calls, [])
                content = service._openrouter_client.calls[0][1]["messages"][-1]["content"]
                self.assertEqual(len(content), len(media) * 2 + 1)

    async def test_groq_404_route_is_quarantined_before_next_text_request(self):
        reply = {"choices": [{"message": {"content": "доступный резерв"}}]}
        service = self.groq_vision_service(
            FakeOpenRouterResponse({}, error_code=404),
            FakeOpenRouterResponse(reply),
            FakeOpenRouterResponse(reply),
        )
        service._settings.groq_fallback_models = ("openai/gpt-oss-120b",)
        await service.generate(PromptBundle("вопрос"), None)
        await service.generate(PromptBundle("вопрос 2"), None)
        self.assertEqual(
            [payload["model"] for _, payload in service._groq_client.calls],
            ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "openai/gpt-oss-120b"],
        )
        self.assertGreater(service.cooldown_remaining("groq", "openai/gpt-oss-20b"), 0)

    async def test_disabled_groq_vision_has_clear_error_without_fallback(self):
        service = self.groq_vision_service()
        service._settings.groq_vision_model = ""
        service._settings.ai_auto_fallback_enabled = False
        bundle = PromptBundle("Реши", (MediaPayload("фото", "image", "image/jpeg", b"img"),))
        with self.assertRaisesRegex(GeminiRequestError, "GROQ_VISION_MODEL"):
            await service.generate(bundle, None)
        self.assertEqual(service._groq_client.calls, [])

    async def test_groq_three_images_continue_with_history_and_original_images(self):
        service = self.groq_vision_service(
            FakeOpenRouterResponse({"choices": [{
                "message": {"content": "Начало"}, "finish_reason": "length",
            }]}),
            FakeOpenRouterResponse({"choices": [{
                "message": {"content": "Конец"}, "finish_reason": "stop",
            }]}),
        )
        images = tuple(
            MediaPayload(str(i), "image", "image/webp", bytes([i])) for i in range(3)
        )
        result = await service.generate(PromptBundle("Реши", images), None)
        self.assertFalse(result.truncated)
        self.assertIn("Начало", result.text)
        self.assertIn("Конец", result.text)
        first, second = [payload for _, payload in service._groq_client.calls]
        self.assertEqual(first["messages"][-1], second["messages"][-3])
        self.assertEqual(second["messages"][-2], {"role": "assistant", "content": "Начало"})
        self.assertEqual(service._groq_client.streamed, [True, True])

    async def test_groq_large_image_body_is_encoded_in_bounded_chunks(self):
        service = self.groq_vision_service()
        image = MediaPayload("фото", "image", "image/jpeg", b"x" * (1024 * 1024 + 1))
        await service.generate(PromptBundle("Реши", (image,)), None)
        self.assertLessEqual(max(service._groq_client.stream_chunk_sizes), 65536)

    async def test_openrouter_limit_error_is_marked_for_auto_deletion(self) -> None:
        service = make_openrouter_service("unused")
        service._openrouter_client = FakeOpenRouterClient(
            [FakeOpenRouterResponse({}, error_code=429)]
        )

        with self.assertRaises(GeminiRequestError) as raised:
            await service.generate(PromptBundle(prompt="вопрос"), None)

        self.assertEqual(raised.exception.delete_after_seconds, 20.0)

    async def test_multimodal_request(self) -> None:
        service = make_service(
            [SimpleNamespace(id="new-id", output_text="ответ")]
        )
        bundle = PromptBundle(
            prompt="вопрос",
            media=(
                MediaPayload(
                    label="фото",
                    kind="image",
                    mime_type="image/jpeg",
                    data=b"image-bytes",
                ),
            ),
        )

        result = await service.generate(bundle, "old-id")

        self.assertEqual(result.text, "ответ")
        self.assertEqual(result.provider, "google")
        self.assertEqual(result.interaction_id, "new-id")
        call = service._client.aio.interactions.calls[0]
        self.assertEqual(call["previous_interaction_id"], "old-id")
        self.assertEqual(call["model"], "gemini-test")
        request_input = call["input"]
        self.assertEqual(request_input[1]["type"], "image")
        self.assertEqual(
            base64.b64decode(request_input[1]["data"]), b"image-bytes"
        )

    async def test_google_interactions_do_not_build_second_media_copy(self) -> None:
        service = make_service(
            [SimpleNamespace(id="new-id", output_text="ответ")]
        )
        bundle = PromptBundle(
            prompt="вопрос",
            media=(MediaPayload("фото", "image", "image/jpeg", b"image"),),
        )

        with patch("bot.gemini._build_generate_content") as generate_builder:
            result = await service.generate(bundle, None)

        self.assertEqual(result.text, "ответ")
        generate_builder.assert_not_called()

    async def test_google_interaction_continues_incomplete_response(self) -> None:
        service = make_service(
            [
                SimpleNamespace(
                    id="partial-id",
                    output_text="Первая часть Gemini",
                    status="incomplete",
                ),
                SimpleNamespace(
                    id="final-id",
                    output_text="Финал Gemini",
                    status="completed",
                ),
            ]
        )

        result = await service.generate(PromptBundle(prompt="реши всё"), None)

        self.assertEqual(
            result.text, "Первая часть Gemini\n\nФинал Gemini"
        )
        self.assertEqual(result.interaction_id, "final-id")
        self.assertFalse(result.truncated)
        calls = service._client.aio.interactions.calls
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1]["previous_interaction_id"], "partial-id")
        self.assertIn("Не повторяй", calls[1]["input"])

    async def test_google_generate_content_continues_max_tokens(self) -> None:
        service = make_service(
            [],
            [
                SimpleNamespace(
                    text="Первая часть generateContent",
                    candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
                ),
                SimpleNamespace(
                    text="Финал generateContent",
                    candidates=[SimpleNamespace(finish_reason="STOP")],
                ),
            ],
        )
        service._interactions_available = False

        result = await service.generate(PromptBundle(prompt="реши всё"), None)

        self.assertEqual(
            result.text,
            "Первая часть generateContent\n\nФинал generateContent",
        )
        self.assertFalse(result.truncated)
        calls = service._client.aio.models.calls
        self.assertEqual(len(calls), 2)
        continuation_contents = calls[1]["contents"]
        self.assertEqual(
            [content.role for content in continuation_contents],
            ["user", "model", "user"],
        )

    async def test_google_generate_content_does_not_build_base64_input(self) -> None:
        service = make_service(
            [],
            [
                SimpleNamespace(
                    text="ответ",
                    candidates=[SimpleNamespace(finish_reason="STOP")],
                )
            ],
        )
        service._interactions_available = False
        bundle = PromptBundle(
            prompt="вопрос",
            media=(MediaPayload("фото", "image", "image/jpeg", b"image"),),
        )

        with patch("bot.gemini._build_input") as input_builder:
            result = await service.generate(bundle, None)

        self.assertEqual(result.text, "ответ")
        input_builder.assert_not_called()

    async def test_google_blocked_partial_response_switches_to_groq(self) -> None:
        service = make_service(
            [],
            [
                SimpleNamespace(
                    text="Частичный ответ, который нельзя отправлять",
                    candidates=[
                        SimpleNamespace(finish_reason="PROHIBITED_CONTENT")
                    ],
                )
            ],
        )
        service._interactions_available = False
        service._settings.ai_auto_fallback_enabled = True
        service._settings.groq_model = "llama-3.1-8b-instant"
        service._settings.groq_max_output_tokens = 256
        service._groq_client = FakeOpenRouterClient(
            [
                FakeOpenRouterResponse(
                    {"choices": [{"message": {"content": "безопасный ответ Groq"}}]}
                )
            ]
        )
        switches: list[ModelSwitchNotice] = []

        async def on_fallback(notice: ModelSwitchNotice) -> None:
            switches.append(notice)

        result = await service.generate(
            PromptBundle(prompt="вопрос"), None, on_fallback=on_fallback
        )

        self.assertEqual(result.text, "безопасный ответ Groq")
        self.assertEqual(result.provider, "groq")
        self.assertEqual(len(switches), 1)
        self.assertEqual(switches[0].reason, "blocked")

    async def test_single_key_uses_local_history_after_other_provider(self) -> None:
        history = (ConversationMessage("assistant", "ответ резерва"),)
        service = make_service(
            [SimpleNamespace(id="next", output_text="ok")],
            [SimpleNamespace(text="ok")],
        )
        await service.generate(PromptBundle("продолжи"), None, history)
        prompt = service._client.aio.interactions.calls[0]["input"]
        self.assertEqual(prompt.count("ответ резерва"), 1)
        service._interactions_available = False
        await service.generate(PromptBundle("продолжи"), None, history)
        prompt = service._client.aio.models.calls[0]["contents"]
        self.assertEqual(prompt.count("ответ резерва"), 1)

    async def test_expired_context_is_retried_without_previous_id(self) -> None:
        service = make_service(
            [
                ContextError("previous_interaction_id not found"),
                SimpleNamespace(id="fresh", output_text="новый ответ"),
            ]
        )

        history = (ConversationMessage("assistant", "старый ответ"),)
        result = await service.generate(PromptBundle(prompt="вопрос"), "expired", history)

        self.assertTrue(result.context_was_reset)
        calls = service._client.aio.interactions.calls
        self.assertEqual(calls[0]["previous_interaction_id"], "expired")
        self.assertEqual(calls[0]["input"], "вопрос")
        self.assertEqual(calls[1]["input"].count("старый ответ"), 1)
        self.assertNotIn("previous_interaction_id", calls[1])

    async def test_location_error_falls_back_to_generate_content(self) -> None:
        service = make_service(
            [LocationError("This API is not available in your current location")],
            [SimpleNamespace(text="резервный ответ")],
        )
        bundle = PromptBundle(
            prompt="вопрос",
            media=(
                MediaPayload(
                    label="фото",
                    kind="image",
                    mime_type="image/jpeg",
                    data=b"image-bytes",
                ),
            ),
        )

        history = (ConversationMessage("user", "первый вопрос"),)
        result = await service.generate(bundle, "old-id", history)

        self.assertEqual(result.text, "резервный ответ")
        self.assertIsNone(result.interaction_id)
        self.assertTrue(result.context_was_reset)
        self.assertFalse(service._interactions_available)
        call = service._client.aio.models.calls[0]
        parts = call["contents"]
        self.assertEqual(parts[1].inline_data.data, b"image-bytes")
        self.assertIn("первый вопрос", parts[-1].text)
        self.assertEqual(parts[1].inline_data.mime_type, "image/jpeg")

    async def test_generate_content_stays_enabled_after_location_error(self) -> None:
        service = make_service(
            [LocationError("Interactions API is not available")],
            [SimpleNamespace(text="первый"), SimpleNamespace(text="второй")],
        )

        first = await service.generate(PromptBundle(prompt="раз"), None)
        second = await service.generate(PromptBundle(prompt="два"), None)

        self.assertEqual(first.text, "первый")
        self.assertEqual(second.text, "второй")
        self.assertEqual(len(service._client.aio.interactions.calls), 1)
        self.assertEqual(len(service._client.aio.models.calls), 2)


if __name__ == "__main__":
    unittest.main()
