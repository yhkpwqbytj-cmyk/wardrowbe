"""Tests for product-image candidate scoring (worker swap helper)."""

from app.services.product_image import score_candidates


class TestScoreCandidates:
    def test_official_domain_ranks_first(self):
        results = [
            {
                "width": 1200,
                "height": 1200,
                "image": "https://cdn.shopify.com/x.jpg",
                "title": "LV bag for sale",
            },
            {
                "width": 1000,
                "height": 1000,
                "image": "https://en.louisvuitton.com/images/x.jpg",
                "title": "Louis Vuitton Pochette Métis",
            },
        ]
        urls = score_candidates(results, "Louis Vuitton Pochette Métis")
        assert urls[0].startswith("https://en.louisvuitton.com")

    def test_small_images_rejected(self):
        results = [{"width": 200, "height": 200, "image": "https://a.com/x.jpg", "title": "x"}]
        assert score_candidates(results, "Louis Vuitton") == []

    def test_accent_insensitive_matching(self):
        results = [
            {"width": 800, "height": 800, "image": "https://x.com/a.jpg", "title": "Some other bag"},
            {"width": 800, "height": 800, "image": "https://x.com/metis.jpg", "title": "Pochette Metis"},
        ]
        urls = score_candidates(results, "Pochette Métis")
        assert urls[0] == "https://x.com/metis.jpg"

    def test_non_http_rejected(self):
        results = [{"width": 900, "height": 900, "image": "data:image/jpeg;base64,xx", "title": "x"}]
        assert score_candidates(results, "anything") == []

    def test_malformed_results_skipped(self):
        results = [
            {"width": "abc", "height": None, "image": "https://a.com/x.jpg"},
            {},
            {"width": 800, "height": 800, "image": "https://a.com/ok.jpg", "title": "ok"},
        ]
        assert score_candidates(results, "ok") == ["https://a.com/ok.jpg"]

    def test_size_breaks_domain_ties(self):
        results = [
            {"width": 700, "height": 700, "image": "https://brand.com/small.jpg", "title": "brand item"},
            {"width": 1600, "height": 1600, "image": "https://brand.com/big.jpg", "title": "brand item"},
        ]
        urls = score_candidates(results, "brand item")
        assert urls[0] == "https://brand.com/big.jpg"

    def test_fewer_title_extras_prefers_exact_model_over_variant(self):
        results = [
            {
                "width": 4096,
                "height": 4096,
                "image": "https://en.louisvuitton.com/reverse.jpg",
                "title": "Pochette Metis Monogram Reverse Canvas - Handbags | LOUIS VUITTON",
            },
            {
                "width": 1180,
                "height": 1180,
                "image": "https://en.louisvuitton.com/classic.jpg",
                "title": "Pochette Metis Monogram Canvas - Handbags | LOUIS VUITTON",
            },
        ]
        urls = score_candidates(results, "Louis Vuitton Pochette Métis")
        assert urls[0] == "https://en.louisvuitton.com/classic.jpg"
