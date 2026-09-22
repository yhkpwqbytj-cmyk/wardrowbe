"""Tests for POST /items/from-outfit-photo (outfit photo -> per-garment items).

Extraction is mocked at its source module: the endpoint imports
extract_garment_crops lazily inside the handler, so patching
app.services.outfit_extraction.extract_garment_crops is picked up at call time
and none of these tests need torch installed.
"""

from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, patch
from uuid import UUID

import pytest
from httpx import AsyncClient
from PIL import Image
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.models.item import ClothingItem
from app.services.item_service import ItemService


def _jpeg_bytes(color: tuple[int, int, int] = (200, 120, 80)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="JPEG")
    return buf.getvalue()


def _crop(name: str) -> dict:
    return {"name": name, "jpeg_bytes": _jpeg_bytes(), "pixel_share": 0.05}


def _upload() -> dict:
    return {"image": ("outfit.jpg", _jpeg_bytes((120, 120, 120)), "image/jpeg")}


def _mock_redis():
    mock_redis = AsyncMock()
    mock_redis.enqueue_job.return_value.job_id = "fake-job-id"
    return mock_redis


class TestFromOutfitPhoto:
    @pytest.mark.asyncio
    async def test_happy_path_creates_one_item_per_garment(
        self, client: AsyncClient, auth_headers, test_user, db_session: AsyncSession
    ):
        crops = [_crop("top"), _crop("pants"), _crop("shoes")]
        with (
            patch(
                "app.services.outfit_extraction.extract_garment_crops",
                return_value=crops,
            ),
            patch("app.api.items.create_pool", new_callable=AsyncMock) as mock_create_pool,
        ):
            mock_create_pool.return_value = _mock_redis()
            response = await client.post(
                "/api/v1/items/from-outfit-photo", files=_upload(), headers=auth_headers
            )

        assert response.status_code == 200, response.text
        data = response.json()
        assert data["items_created"] == 3
        assert len(data["items"]) == 3
        assert mock_create_pool.return_value.enqueue_job.await_count == 3
        for item in data["items"]:
            assert item["type"] == "unknown"
            assert item["status"] == "processing"

        rows = (
            (
                await db_session.execute(
                    select(ClothingItem).where(ClothingItem.user_id == test_user.id)
                )
            )
            .scalars()
            .all()
        )
        assert len(rows) == 3
        assert all(r.ai_job_id == "fake-job-id" for r in rows)

    @pytest.mark.asyncio
    async def test_no_garments_detected_returns_422(
        self, client: AsyncClient, auth_headers, test_user, db_session: AsyncSession
    ):
        with patch(
            "app.services.outfit_extraction.extract_garment_crops", return_value=[]
        ):
            response = await client.post(
                "/api/v1/items/from-outfit-photo", files=_upload(), headers=auth_headers
            )

        assert response.status_code == 422
        assert "No garments detected" in response.json()["detail"]
        rows = (
            (
                await db_session.execute(
                    select(ClothingItem).where(ClothingItem.user_id == test_user.id)
                )
            )
            .scalars()
            .all()
        )
        assert rows == []

    @pytest.mark.asyncio
    async def test_requires_auth(self, client: AsyncClient):
        response = await client.post("/api/v1/items/from-outfit-photo", files=_upload())
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_invalid_image_rejected_before_extraction(
        self, client: AsyncClient, auth_headers
    ):
        with patch(
            "app.services.outfit_extraction.extract_garment_crops"
        ) as mock_extract:
            response = await client.post(
                "/api/v1/items/from-outfit-photo",
                files={"image": ("notes.txt", b"not an image", "text/plain")},
                headers=auth_headers,
            )

        assert response.status_code == 400
        mock_extract.assert_not_called()

    @pytest.mark.asyncio
    async def test_one_crop_failing_does_not_kill_the_rest(
        self, client: AsyncClient, auth_headers, test_user, db_session: AsyncSession
    ):
        """A failure saving crop 2 of 3 must leave crops 1 and 3 committed,
        return 200, and clean up the failed crop's files."""
        crops = [_crop("top"), _crop("pants"), _crop("shoes")]
        real_create = ItemService.create
        calls = {"n": 0}

        async def flaky_create(self, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("simulated crop-2 failure")
            return await real_create(self, **kwargs)

        storage = Path(get_settings().storage_path) / str(test_user.id)
        files_before = len(list(storage.glob("*"))) if storage.exists() else 0

        with (
            patch(
                "app.services.outfit_extraction.extract_garment_crops",
                return_value=crops,
            ),
            patch.object(ItemService, "create", flaky_create),
            patch("app.api.items.create_pool", new_callable=AsyncMock) as mock_create_pool,
        ):
            mock_create_pool.return_value = _mock_redis()
            response = await client.post(
                "/api/v1/items/from-outfit-photo", files=_upload(), headers=auth_headers
            )

        assert response.status_code == 200, response.text
        data = response.json()
        assert data["items_created"] == 2

        rows = (
            (
                await db_session.execute(
                    select(ClothingItem).where(ClothingItem.user_id == test_user.id)
                )
            )
            .scalars()
            .all()
        )
        assert len(rows) == 2

        # The failed crop's files were cleaned up: 2 successful crops x 3 sizes.
        files_after = len(list(storage.glob("*")))
        assert files_after == files_before + 6

    @pytest.mark.asyncio
    async def test_redis_down_still_returns_items(
        self, client: AsyncClient, auth_headers, test_user, db_session: AsyncSession
    ):
        """Redis outage must not fail the upload; items persist as processing
        (the worker's stale sweep recovers them)."""
        with (
            patch(
                "app.services.outfit_extraction.extract_garment_crops",
                return_value=[_crop("top")],
            ),
            patch("app.api.items.create_pool", new_callable=AsyncMock) as mock_create_pool,
        ):
            mock_create_pool.side_effect = ConnectionError("redis down")
            response = await client.post(
                "/api/v1/items/from-outfit-photo", files=_upload(), headers=auth_headers
            )

        assert response.status_code == 200, response.text
        assert response.json()["items_created"] == 1
        row = (
            await db_session.execute(
                select(ClothingItem).where(ClothingItem.user_id == test_user.id)
            )
        ).scalar_one()
        assert row.status.value == "processing"
        assert row.ai_job_id is None
