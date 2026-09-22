"""Brand product-image lookup for confidently-identified items.

When the tagging AI names a specific product (tags.product, e.g. "Louis
Vuitton Pochette Métis"), the worker calls this module to find a clean product
photo and swap it in as the item's main image.

The user's own photo is preserved two ways: kept as an additional image (so it
stays visible in the gallery) and as the item's restorable original (so
"restore original" reverts the swap). Everything here is best-effort — any
failure leaves the user's photo untouched.
"""

from __future__ import annotations

import asyncio
import io
import logging
import shutil
import unicodedata
from urllib.parse import urlparse
from uuid import UUID

import httpx
from PIL import Image

logger = logging.getLogger(__name__)

MIN_DIMENSION = 600
MAX_DOWNLOAD_BYTES = 8 * 1024 * 1024
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)

# e-commerce noise that should not count as a title "extra" when matching
STOPWORDS = {
    "with", "for", "the", "and", "sale", "handbags", "handbag", "bag", "bags",
    "official", "authentic", "used", "pre", "loved", "women", "womens", "girls",
}


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


def score_candidates(results: list[dict], query: str) -> list[str]:
    """Rank search results: official-ish domains first, then title match, then
    fewest extra title words (so the exact model beats a variant like
    "Reverse Canvas"), then image size.

    "Official-ish" = the image URL's domain contains query tokens (e.g.
    louisvuitton.com contains "louis" and "vuitton" for a Louis Vuitton query),
    which floats brand-site product shots above marketplace/blog photos.
    """
    tokens = [t for t in _norm(query).split() if len(t) >= 4]
    token_set = set(tokens)
    scored: list[tuple[int, int, int, int, str]] = []
    for result in results:
        try:
            width = int(result.get("width") or 0)
            height = int(result.get("height") or 0)
        except (TypeError, ValueError):
            continue
        if width < MIN_DIMENSION or height < MIN_DIMENSION:
            continue
        url = result.get("image") or ""
        if not url.startswith("http"):
            continue
        domain = _norm(urlparse(url).netloc)
        title = _norm(result.get("title") or "")
        domain_hits = sum(1 for t in tokens if t in domain)
        title_tokens = {t for t in title.split() if len(t) >= 4 and t.isalnum()}
        title_hits = sum(1 for t in tokens if t in title_tokens)
        extras = len({t for t in title_tokens if t not in token_set and t not in STOPWORDS})
        scored.append((domain_hits, title_hits, -extras, width * height, url))
    scored.sort(reverse=True)
    return [s[4] for s in scored]


def search_product_images(query: str, max_results: int = 12) -> list[dict]:
    from ddgs import DDGS

    return DDGS().images(query, max_results=max_results)


def download_image(url: str) -> bytes | None:
    """Download and validate a candidate image. Returns bytes or None."""
    with httpx.Client(
        follow_redirects=True, timeout=25, headers={"User-Agent": USER_AGENT}
    ) as client:
        response = client.get(url)
        response.raise_for_status()
        content = response.content
    if not content or len(content) > MAX_DOWNLOAD_BYTES:
        return None
    try:
        with Image.open(io.BytesIO(content)) as img:
            if min(img.size) < MIN_DIMENSION:
                return None
    except Exception:
        return None
    return content


async def swap_item_to_product_image(db, item_id: UUID, product: str) -> bool:
    """Fetch a product photo for `product` and swap it in as the item's image.

    Returns True when the swap happened. Never raises for "couldn't find a
    suitable image" — that just returns False.
    """
    from sqlalchemy import func, select

    from app.models.item import ClothingItem, ItemImage
    from app.services.image_service import ImageService

    result = await db.execute(select(ClothingItem).where(ClothingItem.id == item_id))
    item = result.scalar_one_or_none()
    if item is None:
        return False
    # Already swapped (or background-replaced) once: original_image_path is
    # set and a second swap would stack product images. Don't.
    if item.original_image_path:
        return False

    # Enrich the query with the item's own color so same-model variants
    # (e.g. black empreinte vs brown monogram) rank below the right colorway.
    # Deliberately NOT the material tag: "leather" gets guessed for coated
    # canvas and would drag real-leather variants up.
    query = product
    if item.primary_color:
        query = f"{product} {item.primary_color}"

    candidates = await asyncio.to_thread(search_product_images, query)
    urls = score_candidates(candidates or [], query)
    if not urls:
        logger.info(f"No product-image candidates for {product!r} (item {item_id})")
        return False

    image_bytes: bytes | None = None
    used_url: str | None = None
    # Try several candidates: official brand CDNs often block non-browser
    # fetches (Akamai 403), so fall through to the next-best fetchable shot.
    for url in urls[:8]:
        try:
            image_bytes = await asyncio.to_thread(download_image, url)
        except Exception as e:
            logger.info(f"Product image download failed ({url[:80]}): {e}")
            continue
        if image_bytes:
            used_url = url
            break
    if not image_bytes:
        return False

    image_service = ImageService()
    new_paths = await image_service.process_and_store(
        user_id=item.user_id,
        image_data=image_bytes,
        original_filename="product-image.jpg",
    )

    # Preserve the user's photo: copy the file for restore-original, and keep
    # the existing paths around as an additional image.
    backup_path = f"{item.image_path.rsplit('.', 1)[0]}_orig.jpg"
    if not (image_service.storage_path / backup_path).exists():
        await asyncio.to_thread(
            shutil.copy2,
            image_service.storage_path / item.image_path,
            image_service.storage_path / backup_path,
        )

    count = (
        await db.execute(select(func.count()).where(ItemImage.item_id == item.id))
    ).scalar() or 0
    if count < 4:
        db.add(
            ItemImage(
                item_id=item.id,
                image_path=item.image_path,
                medium_path=item.medium_path,
                thumbnail_path=item.thumbnail_path,
                position=count,
            )
        )

    item.original_image_path = backup_path
    item.image_path = new_paths["image_path"]
    item.medium_path = new_paths.get("medium_path")
    item.thumbnail_path = new_paths.get("thumbnail_path")
    item.image_hash = new_paths.get("image_hash")
    await db.commit()
    logger.info(f"Swapped item {item_id} to product image: {used_url}")
    return True
