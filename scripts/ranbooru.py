from io import BytesIO
import html
import importlib
import json
import os
import random
import re

import gradio as gr
import numpy as np
from PIL import Image
import requests

try:
    import requests_cache
except ImportError:
    requests_cache = None

from modules import scripts, shared
from modules.processing import StableDiffusionProcessingImg2Img, process_images
from modules import deepbooru
from modules.ui_components import InputAccordion

extension_root = scripts.basedir()
user_data_dir = os.path.join(extension_root, "user")
user_search_dir = os.path.join(user_data_dir, "search")
user_remove_dir = os.path.join(user_data_dir, "remove")
user_credentials_dir = os.path.join(user_data_dir, "credentials")
os.makedirs(user_search_dir, exist_ok=True)
os.makedirs(user_remove_dir, exist_ok=True)
os.makedirs(user_credentials_dir, exist_ok=True)


class CredentialsManager:
    def __init__(self, root_dir):
        self.extension_root = root_dir
        self.credentials_dir = os.path.join(root_dir, "user", "credentials")
        self.credentials_file = os.path.join(self.credentials_dir, "credentials.json")
        os.makedirs(self.credentials_dir, exist_ok=True)
        if not os.path.exists(self.credentials_file):
            self._save_credentials({})

    def _load_credentials(self):
        try:
            with open(self.credentials_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return {}

    def _save_credentials(self, credentials):
        with open(self.credentials_file, "w", encoding="utf-8") as f:
            json.dump(credentials, f, indent=2)

    def save_booru_credentials(self, booru_name, api_key, user_id=None):
        credentials = self._load_credentials()
        credentials.setdefault(booru_name, {})
        credentials[booru_name]["api_key"] = api_key
        if user_id is not None:
            credentials[booru_name]["user_id"] = user_id
        self._save_credentials(credentials)

    def get_booru_credentials(self, booru_name):
        return self._load_credentials().get(booru_name, {})

    def has_credentials(self, booru_name):
        credentials = self.get_booru_credentials(booru_name)
        return bool((credentials.get("api_key") or "").strip())

    def clear_booru_credentials(self, booru_name):
        credentials = self._load_credentials()
        if booru_name in credentials:
            del credentials[booru_name]
            self._save_credentials(credentials)


credentials_manager = CredentialsManager(extension_root)

for _default_txt in (
    os.path.join(user_search_dir, "tags_search.txt"),
    os.path.join(user_remove_dir, "tags_remove.txt"),
):
    if not os.path.isfile(_default_txt):
        with open(_default_txt, "w", encoding="utf-8"):
            pass

COLORED_BG = [
    "black_background", "aqua_background", "white_background", "colored_background",
    "gray_background", "blue_background", "green_background", "red_background",
    "brown_background", "purple_background", "yellow_background", "orange_background",
    "pink_background", "plain", "transparent_background", "simple_background",
    "two-tone_background", "grey_background",
]
ADD_BG = ["outdoors", "indoors"]
BW_BG = ["monochrome", "greyscale", "grayscale"]

DEFAULT_BAD_TAGS = [
    "mixed-language_text", "watermark", "text", "english_text", "speech_bubble",
    "signature", "artist_name", "censored", "bar_censor", "translation",
    "twitter_username", "twitter_logo", "patreon_username", "commentary_request",
    "tagme", "commentary", "character_name", "mosaic_censoring", "instagram_username",
    "text_focus", "english_commentary", "comic", "translation_request", "fake_text",
    "translated", "paid_reward_available", "thought_bubble", "multiple_views",
    "silent_comic", "out-of-frame_censoring", "symbol-only_commentary", "3koma",
    "2koma", "character_watermark", "spoken_question_mark", "japanese_text",
    "spanish_text", "language_text", "fanbox_username", "commission", "original",
    "ai_generated", "stable_diffusion", "tagme_(artist)", "text_bubble", "qr_code",
    "chinese_commentary", "korean_text", "partial_commentary", "chinese_text",
    "copyright_request", "heart_censor", "censored_nipples", "page_number", "scan",
    "fake_magazine_cover", "korean_commentary",
]

TAG_CATEGORIES = ("general", "character", "copyright", "artist", "meta")
DEFAULT_TAG_CATEGORIES = ["general", "character", "copyright"]

ATTRIBUTE_FILTER_GROUPS = {
    "Hair & Eyes": {
        "tokens": {
            "hair", "hairband", "hairclip", "hairpin", "hairstyle", "haircut", "hairs",
            "ponytail", "twintails", "sidetail", "braid", "braids", "ahoge", "bangs",
            "sidelocks", "ringlets", "chignon", "odango", "pigtails", "afro", "dreadlocks",
            "mohawk", "mullet", "eye", "eyes", "eyed", "eyebrow", "eyebrows", "eyelashes",
            "eyeshadow", "pupil", "pupils", "sclera", "iris", "heterochromia", "tsurime",
            "tareme", "sanpaku",
        },
        "exact": {
            "hair_bun", "double_bun", "hair_ornament", "hair_ribbon", "hair_flower",
            "hair_between_eyes", "hair_over_one_eye", "hair_over_eyes", "split-color_hair",
            "multicolored_hair", "two-tone_hair", "gradient_hair", "floating_hair",
            "messy_hair", "curly_hair", "wavy_hair", "drill_hair", "half-closed_eyes",
            "empty_eyes", "sparkling_eyes", "ringed_eyes", "solid_circle_eyes",
        },
        "suffixes": (),
    },
    "Body & Physique": {
        "tokens": {
            "breasts", "breast", "cleavage", "nipples", "areola", "thighs", "thigh",
            "midriff", "navel", "abs", "buttocks", "collarbone", "armpits", "tanlines",
            "freckles", "tanned", "petite", "muscular", "chubby", "plump", "curvy",
            "slender", "skinny", "loli", "shota",
        },
        "exact": {
            "flat_chest", "small_breasts", "medium_breasts", "large_breasts", "huge_breasts",
            "gigantic_breasts", "wide_hips", "thick_thighs", "narrow_waist", "slim_waist",
            "dark_skin", "pale_skin", "dark-skinned_female", "dark-skinned_male",
            "tall_female", "tall_male", "short_female", "short_male", "muscular_female",
            "muscular_male", "mature_female", "mature_male", "bare_shoulders",
        },
        "suffixes": (),
    },
    "Clothing": {
        "tokens": {
            "shirt", "t-shirt", "blouse", "skirt", "miniskirt", "dress", "sundress",
            "sweater", "cardigan", "hoodie", "jacket", "coat", "blazer", "vest", "suit",
            "uniform", "serafuku", "panties", "underwear", "bra", "lingerie", "bikini",
            "swimsuit", "leotard", "bodysuit", "thighhighs", "stockings", "pantyhose",
            "socks", "shoes", "boots", "heels", "loafers", "sneakers", "sandals", "hat",
            "cap", "beret", "necktie", "bowtie", "scarf", "gloves", "cape", "cloak",
            "kimono", "yukata", "obi", "hakama", "shorts", "jeans", "pants", "trousers",
            "leggings", "apron", "armor", "clothes", "clothing", "outfit", "attire",
            "choker", "nude", "naked", "topless", "bottomless", "clothed",
        },
        "exact": {
            "sailor_collar", "school_uniform", "one-piece_swimsuit", "high_heels",
            "fingerless_gloves", "completely_nude", "maid_headdress", "witch_hat",
        },
        "suffixes": (),
    },
    "Background": {
        "tokens": {
            "indoors", "outdoors", "scenery", "landscape", "cityscape", "sky", "clouds",
            "sunset", "sunrise", "night_sky", "starry_sky", "bedroom", "classroom",
            "street", "city", "forest", "beach", "ocean", "park", "cafe", "kitchen",
            "library", "bathroom", "hallway", "rooftop", "nature", "architecture",
        },
        "exact": set(COLORED_BG) | set(ADD_BG) | {
            "train_interior", "starry_sky", "night_sky", "cloud_sky", "blue_sky",
            "cherry_blossoms", "building", "buildings",
        },
        "suffixes": ("_background",),
    },
}

POST_AMOUNT = 100
COUNT = 100
DEBUG = False
HTTP_TIMEOUT = 20
INSERT_POSITIONS = ["Append (End)", "Prepend (Start)", "Replace"]

RATING_TYPES = {
    "none": {"All": "All"},
    "full": {
        "All": "All",
        "Safe": "safe",
        "Questionable": "questionable",
        "Explicit": "explicit",
    },
    "single": {
        "All": "All",
        "Safe": "g",
        "Sensitive": "s",
        "Questionable": "q",
        "Explicit": "e",
    },
}
RATINGS = {
    "e621": RATING_TYPES["full"],
    "danbooru": RATING_TYPES["single"],
    "aibooru": RATING_TYPES["full"],
    "yande.re": RATING_TYPES["full"],
    "konachan": RATING_TYPES["full"],
    "safebooru": RATING_TYPES["none"],
    "rule34": RATING_TYPES["full"],
    "xbooru": RATING_TYPES["full"],
    "gelbooru": RATING_TYPES["single"],
}

_PLACEHOLDER_RE = re.compile(r"\[ranbooru(?::([a-z_]+))?\]", re.IGNORECASE)
_UNESCAPED_PAREN_RE = re.compile(r"(?<!\\)([()])")


def _split_tags(raw):
    if isinstance(raw, list):
        return [str(t).strip() for t in raw if str(t).strip()]
    return [part.strip() for part in str(raw or "").split() if part.strip()]


def _normalize_tag_key(tag):
    clean = str(tag or "").strip().lower().replace("\\(", "(").replace("\\)", ")")
    return clean.replace(" ", "_")


def _escape_parens(tag):
    return _UNESCAPED_PAREN_RE.sub(r"\\\1", tag)


def _clean_commas(text):
    lines = []
    for line in str(text or "").splitlines():
        parts = [part.strip(" \t") for part in line.split(",")]
        parts = [part for part in parts if part]
        lines.append(", ".join(parts))
    return "\n".join(lines).strip()


def _join_prompt_parts(*parts):
    non_empty = [str(p).strip() for p in parts if str(p or "").strip()]
    if not non_empty:
        return ""
    return _clean_commas(", ".join(non_empty))


def matches_attribute_groups(tag, selected_groups):
    """Return True if a normalized tag matches any selected attribute group on token boundaries."""
    if not selected_groups:
        return False
    norm = _normalize_tag_key(tag)
    if not norm:
        return False
    tokens = set(tok for tok in re.split(r"[\s_-]+", norm) if tok)
    for group_name in selected_groups:
        spec = ATTRIBUTE_FILTER_GROUPS.get(group_name)
        if not spec:
            continue
        if norm in spec["exact"]:
            return True
        if any(norm.endswith(sfx) for sfx in spec["suffixes"]):
            return True
        if tokens & spec["tokens"]:
            return True
    return False


def _build_session(use_cache):
    """Create a per-run HTTP session so global requests monkey-patching never happens."""
    if use_cache and requests_cache is not None:
        cache_path = os.path.join(user_data_dir, "ranbooru_cache")
        return requests_cache.CachedSession(cache_path, backend="sqlite", expire_after=3600)
    return requests.Session()


def get_available_ratings(booru):
    choices = list(RATINGS.get(booru, RATING_TYPES["none"]).keys())
    return gr.update(choices=choices, value="All")


def show_fringe_benefits(booru):
    return gr.update(visible=(booru == "gelbooru"))


def check_exception(booru, parameters):
    post_id = (parameters.get("post_id") or "").strip()
    tags = (parameters.get("tags") or "").strip()
    rating = parameters.get("mature_rating", "All")
    if booru in ("konachan", "yande.re", "aibooru") and post_id:
        raise ValueError(f"{booru} does not support post IDs")
    if booru == "danbooru" and not post_id:
        tag_list = [t.strip() for t in tags.split(",") if t.strip()]
        if rating and rating != "All":
            tag_list.append(f"rating:{RATINGS['danbooru'][rating]}")
        if len(tag_list) > 2:
            raise ValueError(
                "Danbooru anonymous search supports at most 2 tags (including Mature Rating)."
            )


def _build_query_tags(booru, raw_tags, mature_rating):
    tag_list = [t.strip() for t in (raw_tags or "").split(",") if t.strip()]
    if mature_rating and mature_rating != "All":
        rating_code = RATINGS.get(booru, {}).get(mature_rating)
        if rating_code and rating_code != "All":
            tag_list.append(f"rating:{rating_code}")
    if booru == "danbooru":
        if len(tag_list) > 2:
            raise ValueError(
                "Danbooru anonymous search supports at most 2 tags (including Mature Rating)."
            )
        if len(tag_list) < 2 and "-animated" not in tag_list:
            tag_list.append("-animated")
    elif "-animated" not in tag_list:
        tag_list.append("-animated")
    return "&tags=" + "+".join(tag_list) if tag_list else ""


def _attach_flat_categories(post):
    tags = _split_tags(post.get("tags") or "")
    post["tags"] = " ".join(tags)
    post["_categories"] = {
        "general": list(tags),
        "character": [],
        "copyright": [],
        "artist": [],
        "meta": [],
    }
    return post


def _attach_danbooru_categories(post):
    has_structured = any(f"tag_string_{cat}" in post for cat in TAG_CATEGORIES)
    if has_structured:
        cats = {}
        all_parts = []
        for cat in TAG_CATEGORIES:
            cat_tags = _split_tags(post.get(f"tag_string_{cat}") or "")
            cats[cat] = cat_tags
            all_parts.extend(cat_tags)
        post["tags"] = post.get("tag_string") or " ".join(all_parts)
        post["_categories"] = cats
    else:
        raw = post.get("tag_string") or post.get("tags") or ""
        tags = _split_tags(raw)
        post["tags"] = " ".join(tags)
        post["_categories"] = {
            "general": list(tags),
            "character": [],
            "copyright": [],
            "artist": [],
            "meta": [],
        }
    return post


def _attach_e621_categories(post):
    raw_tags = post.get("tags")
    if isinstance(raw_tags, dict):
        general = _split_tags(raw_tags.get("general", [])) + _split_tags(raw_tags.get("species", []))
        cats = {
            "general": general,
            "character": _split_tags(raw_tags.get("character", [])),
            "copyright": _split_tags(raw_tags.get("copyright", [])),
            "artist": _split_tags(raw_tags.get("artist", [])),
            "meta": _split_tags(raw_tags.get("meta", [])),
        }
        all_parts = []
        for cat in TAG_CATEGORIES:
            all_parts.extend(cats[cat])
        post["tags"] = " ".join(all_parts)
        post["_categories"] = cats
    else:
        _attach_flat_categories(post)
    if isinstance(post.get("score"), dict):
        post["score"] = post["score"].get("total", 0)
    return post


class Booru:
    def __init__(self, booru, booru_url, session=None):
        self.booru = booru
        self.booru_url = booru_url
        self.session = session or requests.Session()
        self.last_url = ""
        self.headers = {"user-agent": "sd-webui-ranbooru-reforge/1.3"}

    def _get_json(self, url, **kwargs):
        self.last_url = url
        res = self.session.get(url, headers=self.headers, timeout=HTTP_TIMEOUT, **kwargs)
        res.raise_for_status()
        try:
            return res.json()
        except ValueError as err:
            snippet = (res.text or "").strip()[:200]
            raise ValueError(f"Invalid response from {self.booru}: {snippet}") from err

    def get_data(self, add_tags, max_pages=10, id=""):
        raise NotImplementedError

    def get_post(self, add_tags, max_pages=10, id=""):
        raise NotImplementedError


class Gelbooru(Booru):
    def __init__(self, fringe_benefits, api_key=None, user_id=None, session=None):
        super().__init__(
            "gelbooru",
            f"https://gelbooru.com/index.php?page=dapi&s=post&q=index&json=1&limit={POST_AMOUNT}",
            session=session,
        )
        self.fringeBenefits = fringe_benefits
        self.api_key = api_key
        self.user_id = user_id

    def get_data(self, add_tags, max_pages=10, id=""):
        global COUNT
        loop_msg = True
        pages = max(int(max_pages), 1)
        posts = []
        for _ in range(2):
            query_tags = "" if id else add_tags
            pid = 0 if id else random.randint(0, pages - 1)
            api_params = f"&pid={pid}{id}{query_tags}"
            if self.api_key and self.user_id:
                api_params += f"&api_key={self.api_key}&user_id={self.user_id}"
            url = f"{self.booru_url}{api_params}"
            cookies = {"fringeBenefits": "yup"} if self.fringeBenefits else None
            data = self._get_json(url, cookies=cookies)
            attrs = data.get("@attributes") if isinstance(data, dict) else {}
            COUNT = int((attrs or {}).get("count") or 0)
            raw_posts = (data.get("post") if isinstance(data, dict) else None) or []
            if isinstance(raw_posts, dict):
                raw_posts = [raw_posts]
            posts = [_attach_flat_categories(dict(p)) for p in raw_posts]
            if not id and COUNT <= pages * POST_AMOUNT:
                pages = max(COUNT // POST_AMOUNT + 1, 1)
                if loop_msg:
                    print(f" Processing {COUNT} results.")
                    loop_msg = False
                continue
            print(f" Processing {pages * POST_AMOUNT} out of {COUNT} results.")
            break
        return {"post": posts}

    def get_post(self, add_tags, max_pages=10, id=""):
        return self.get_data(add_tags, max_pages, f"&id={id}")


class XBooru(Booru):
    def __init__(self, session=None):
        super().__init__(
            "xbooru",
            f"https://xbooru.com/index.php?page=dapi&s=post&q=index&json=1&limit={POST_AMOUNT}",
            session=session,
        )

    def get_data(self, add_tags, max_pages=10, id=""):
        global COUNT
        loop_msg = True
        pages = max(int(max_pages), 1)
        posts = []
        for _ in range(2):
            query_tags = "" if id else add_tags
            pid = 0 if id else random.randint(0, pages - 1)
            url = f"{self.booru_url}&pid={pid}{id}{query_tags}"
            data = self._get_json(url)
            raw_posts = data.get("post") if isinstance(data, dict) else data
            raw_posts = raw_posts or []
            if isinstance(raw_posts, dict):
                raw_posts = [raw_posts]
            posts = []
            for item in raw_posts:
                post = dict(item)
                if post.get("directory") and post.get("image"):
                    post["file_url"] = f"https://xbooru.com/images/{post['directory']}/{post['image']}"
                posts.append(_attach_flat_categories(post))
            COUNT = len(posts)
            if not id and COUNT == 0 and pages > 1:
                pages = 2
                if loop_msg:
                    print(f" Processing {COUNT} results.")
                    loop_msg = False
                continue
            print(f" Processing {len(posts)} results.")
            break
        return {"post": posts}

    def get_post(self, add_tags, max_pages=10, id=""):
        return self.get_data(add_tags, max_pages, f"&id={id}")


class Rule34(Booru):
    def __init__(self, session=None):
        super().__init__(
            "rule34",
            f"https://api.rule34.xxx/index.php?page=dapi&s=post&q=index&json=1&limit={POST_AMOUNT}",
            session=session,
        )

    def get_data(self, add_tags, max_pages=10, id=""):
        global COUNT
        loop_msg = True
        pages = max(int(max_pages), 1)
        posts = []
        for _ in range(2):
            query_tags = "" if id else add_tags
            pid = 0 if id else random.randint(0, pages - 1)
            url = f"{self.booru_url}&pid={pid}{id}{query_tags}"
            data = self._get_json(url)
            raw_posts = data.get("post") if isinstance(data, dict) else data
            raw_posts = raw_posts or []
            if isinstance(raw_posts, dict):
                raw_posts = [raw_posts]
            posts = [_attach_flat_categories(dict(p)) for p in raw_posts]
            COUNT = len(posts)
            if not id and COUNT == 0 and pages > 1:
                pages = 2
                if loop_msg:
                    print(f" Processing {COUNT} results.")
                    loop_msg = False
                continue
            print("Found enough results" if COUNT else "No posts found")
            break
        return {"post": posts}

    def get_post(self, add_tags, max_pages=10, id=""):
        return self.get_data(add_tags, max_pages, f"&id={id}")


class Safebooru(Booru):
    def __init__(self, session=None):
        super().__init__(
            "safebooru",
            f"https://safebooru.org/index.php?page=dapi&s=post&q=index&json=1&limit={POST_AMOUNT}",
            session=session,
        )

    def get_data(self, add_tags, max_pages=10, id=""):
        global COUNT
        loop_msg = True
        pages = max(int(max_pages), 1)
        posts = []
        for _ in range(2):
            query_tags = "" if id else add_tags
            pid = 0 if id else random.randint(0, pages - 1)
            url = f"{self.booru_url}&pid={pid}{id}{query_tags}"
            data = self._get_json(url)
            raw_posts = data.get("post") if isinstance(data, dict) else data
            raw_posts = raw_posts or []
            if isinstance(raw_posts, dict):
                raw_posts = [raw_posts]
            posts = []
            for item in raw_posts:
                post = dict(item)
                if post.get("directory") and post.get("image"):
                    post["file_url"] = f"https://safebooru.org/images/{post['directory']}/{post['image']}"
                posts.append(_attach_flat_categories(post))
            COUNT = len(posts)
            if not id and COUNT == 0 and pages > 1:
                pages = 2
                if loop_msg:
                    print(f" Processing {COUNT} results.")
                    loop_msg = False
                continue
            print(f" Processing {COUNT} results.")
            break
        return {"post": posts}

    def get_post(self, add_tags, max_pages=10, id=""):
        return self.get_data(add_tags, max_pages, f"&id={id}")


class Konachan(Booru):
    def __init__(self, session=None):
        super().__init__(
            "konachan",
            f"https://konachan.com/post.json?limit={POST_AMOUNT}",
            session=session,
        )

    def get_data(self, add_tags, max_pages=10, id=""):
        global COUNT
        loop_msg = True
        pages = max(int(max_pages), 1)
        posts = []
        for _ in range(2):
            query_tags = "" if id else add_tags
            page = 1 if id else random.randint(1, pages)
            url = f"{self.booru_url}&page={page}{id}{query_tags}"
            data = self._get_json(url)
            raw_posts = data if isinstance(data, list) else []
            posts = [_attach_flat_categories(dict(p)) for p in raw_posts]
            COUNT = len(posts)
            if COUNT == 0 and pages > 1:
                pages = 2
                if loop_msg:
                    print(f" Processing {COUNT} results.")
                    loop_msg = False
                continue
            print("Found enough results" if COUNT else "No posts found")
            break
        return {"post": posts}

    def get_post(self, add_tags, max_pages=10, id=""):
        raise ValueError("Konachan does not support post IDs")


class Yandere(Booru):
    def __init__(self, session=None):
        super().__init__(
            "yande.re",
            f"https://yande.re/post.json?limit={POST_AMOUNT}",
            session=session,
        )

    def get_data(self, add_tags, max_pages=10, id=""):
        global COUNT
        loop_msg = True
        pages = max(int(max_pages), 1)
        posts = []
        for _ in range(2):
            query_tags = "" if id else add_tags
            page = 1 if id else random.randint(1, pages)
            url = f"{self.booru_url}&page={page}{id}{query_tags}"
            data = self._get_json(url)
            raw_posts = data if isinstance(data, list) else []
            posts = [_attach_flat_categories(dict(p)) for p in raw_posts]
            COUNT = len(posts)
            if COUNT == 0 and pages > 1:
                pages = 2
                if loop_msg:
                    print(f" Processing {COUNT} results.")
                    loop_msg = False
                continue
            print("Found enough results" if COUNT else "No posts found")
            break
        return {"post": posts}

    def get_post(self, add_tags, max_pages=10, id=""):
        raise ValueError("Yande.re does not support post IDs")


class AIBooru(Booru):
    def __init__(self, session=None):
        super().__init__(
            "AIBooru",
            f"https://aibooru.online/posts.json?limit={POST_AMOUNT}",
            session=session,
        )

    def get_data(self, add_tags, max_pages=10, id=""):
        global COUNT
        loop_msg = True
        pages = max(int(max_pages), 1)
        posts = []
        for _ in range(2):
            query_tags = "" if id else add_tags
            page = 1 if id else random.randint(1, pages)
            url = f"{self.booru_url}&page={page}{id}{query_tags}"
            data = self._get_json(url)
            raw_posts = data if isinstance(data, list) else []
            posts = [_attach_danbooru_categories(dict(p)) for p in raw_posts]
            COUNT = len(posts)
            if COUNT == 0 and pages > 1:
                pages = 2
                if loop_msg:
                    print(f" Processing {COUNT} results.")
                    loop_msg = False
                continue
            print("Found enough results" if COUNT else "No posts found")
            break
        return {"post": posts}

    def get_post(self, add_tags, max_pages=10, id=""):
        raise ValueError("AIBooru does not support post IDs")


class Danbooru(Booru):
    def __init__(self, session=None):
        super().__init__(
            "danbooru",
            f"https://danbooru.donmai.us/posts.json?limit={POST_AMOUNT}",
            session=session,
        )

    def get_data(self, add_tags, max_pages=10, id=""):
        global COUNT
        loop_msg = True
        pages = max(int(max_pages), 1)
        posts = []
        for _ in range(2):
            query_tags = "" if id else add_tags
            page = 1 if id else random.randint(1, pages)
            url = f"{self.booru_url}&page={page}{id}{query_tags}"
            data = self._get_json(url)
            raw_posts = data if isinstance(data, list) else []
            posts = [_attach_danbooru_categories(dict(p)) for p in raw_posts]
            COUNT = len(posts)
            if COUNT == 0 and pages > 1:
                pages = 2
                if loop_msg:
                    print(f" Processing {COUNT} results.")
                    loop_msg = False
                continue
            print("Found enough results" if COUNT else "No posts found")
            break
        return {"post": posts}

    def get_post(self, add_tags, max_pages=10, id=""):
        url = f"https://danbooru.donmai.us/posts/{id}.json"
        data = self._get_json(url)
        post = _attach_danbooru_categories(dict(data))
        return {"post": [post]}


class e621(Booru):
    def __init__(self, session=None):
        super().__init__(
            "e621",
            f"https://e621.net/posts.json?limit={POST_AMOUNT}",
            session=session,
        )

    def get_data(self, add_tags, max_pages=10, id=""):
        global COUNT
        loop_msg = True
        pages = max(int(max_pages), 1)
        posts = []
        for _ in range(2):
            query_tags = "" if id else add_tags
            page = 1 if id else random.randint(1, pages)
            url = f"{self.booru_url}&page={page}{id}{query_tags}"
            data = self._get_json(url)
            raw_posts = (data.get("posts") if isinstance(data, dict) else []) or []
            posts = [_attach_e621_categories(dict(p)) for p in raw_posts]
            COUNT = len(posts)
            if COUNT == 0 and pages > 1:
                pages = 2
                if loop_msg:
                    print(f" Processing {COUNT} results.")
                    loop_msg = False
                continue
            print("Found enough results" if COUNT else "No posts found")
            break
        return {"post": posts}

    def get_post(self, add_tags, max_pages=10, id=""):
        url = f"https://e621.net/posts/{id}.json"
        data = self._get_json(url)
        raw_post = data.get("post") if isinstance(data, dict) and "post" in data else data
        post = _attach_e621_categories(dict(raw_post))
        return {"post": [post]}


def select_post_tags(
    post,
    enabled_categories=None,
    bad_tags=None,
    exclude_attributes=None,
    shuffle_tags=False,
    change_dash=False,
    limit_tags=1.0,
    max_tags=100,
    mix_posts=None,
):
    """Extract, filter, format, and truncate tags from a post (or mixed posts) cleanly."""
    active_cats = list(enabled_categories) if enabled_categories is not None else list(DEFAULT_TAG_CATEGORIES)
    exact_bad = set()
    wildcard_bad = []
    for raw_bad in bad_tags or ():
        clean_bad = html.unescape(str(raw_bad or "")).strip().lower().replace(" ", "_")
        if not clean_bad:
            continue
        if "*" in clean_bad:
            part = clean_bad.replace("*", "")
            if part:
                wildcard_bad.append(part)
        else:
            exact_bad.add(clean_bad)

    source_posts = list(mix_posts) if mix_posts else [post]
    raw_by_cat = {cat: [] for cat in TAG_CATEGORIES}
    for item in source_posts:
        item_cats = item.get("_categories")
        if not isinstance(item_cats, dict):
            item_cats = {"general": _split_tags(item.get("tags") or "")}
        for cat in TAG_CATEGORIES:
            raw_by_cat[cat].extend(_split_tags(item_cats.get(cat, [])))

    def _clean_list(tag_list):
        kept = []
        seen = set()
        for raw_tag in tag_list:
            unescaped = html.unescape(str(raw_tag)).strip()
            norm = _normalize_tag_key(unescaped)
            if not norm or norm in seen:
                continue
            if norm in exact_bad or any(sub in norm for sub in wildcard_bad):
                continue
            if matches_attribute_groups(norm, exclude_attributes):
                continue
            seen.add(norm)
            kept.append(unescaped)
        return kept

    cleaned_by_cat = {cat: _clean_list(raw_by_cat[cat]) for cat in TAG_CATEGORIES}

    combined = []
    seen_combined = set()
    for cat in TAG_CATEGORIES:
        if cat not in active_cats:
            continue
        for tag in cleaned_by_cat[cat]:
            norm = _normalize_tag_key(tag)
            if norm not in seen_combined:
                seen_combined.add(norm)
                combined.append(tag)

    # Flat boorus place everything in general; keep general tags if structured cats yielded nothing
    if not combined and not any(cleaned_by_cat[c] for c in TAG_CATEGORIES if c != "general"):
        if "general" in active_cats or not active_cats:
            combined = list(cleaned_by_cat["general"])

    if shuffle_tags and combined:
        combined = random.sample(combined, len(combined))

    if limit_tags < 1.0 and combined:
        combined = combined[: int(len(combined) * float(limit_tags))]
    if max_tags and int(max_tags) > 0:
        combined = combined[: int(max_tags)]

    def _format_list(tag_list):
        out = []
        for tag in tag_list:
            t = _escape_parens(tag)
            if change_dash:
                t = t.replace("_", " ")
            out.append(t)
        return ", ".join(out)

    formatted_by_cat = {cat: _format_list(cleaned_by_cat[cat]) for cat in TAG_CATEGORIES}
    return _format_list(combined), formatted_by_cat


def compose_prompt(base_prompt, tags_str, position="Append (End)", category_tags=None):
    """Inject Ranbooru tags via [ranbooru] placeholders or positional placement with clean commas."""
    base = "" if base_prompt is None else str(base_prompt)
    tags = "" if tags_str is None else str(tags_str).strip()
    cats = category_tags or {}

    if _PLACEHOLDER_RE.search(base):
        def _repl(match):
            sub_cat = (match.group(1) or "").strip().lower()
            if not sub_cat:
                return tags
            if sub_cat in cats:
                val = (cats.get(sub_cat) or "").strip()
                if val or sub_cat != "general":
                    return val
            if sub_cat == "general":
                return tags
            return ""

        replaced = _PLACEHOLDER_RE.sub(_repl, base)
        return _clean_commas(replaced)

    if position == "Replace":
        return _clean_commas(tags) if tags else _clean_commas(base)
    if position == "Prepend (Start)":
        return _join_prompt_parts(tags, base)
    return _join_prompt_parts(base, tags)


def generate_chaos(pos_tags, neg_tags, chaos_amount):
    """Mix tags randomly between positive and negative prompts."""
    chaos_list = list(
        dict.fromkeys(
            tag.strip()
            for tag in str(pos_tags or "").split(",") + str(neg_tags or "").split(",")
            if tag.strip()
        )
    )
    random.shuffle(chaos_list)
    len_list = round(len(chaos_list) * chaos_amount)
    pos_list = chaos_list[len_list:]
    neg_list = chaos_list[:len_list]
    random.shuffle(neg_list)
    return _clean_commas(", ".join(pos_list)), _clean_commas(", ".join(neg_list))


def resize_image(img, width, height, cropping=True):
    if cropping:
        x, y = img.size
        if x < y:
            wpercent = width / float(img.size[0])
            hsize = int(float(img.size[1]) * float(wpercent))
            img_new = img.resize((width, hsize))
            if img_new.size[1] < height:
                hpercent = height / float(img.size[1])
                wsize = int(float(img.size[0]) * float(hpercent))
                img_new = img.resize((wsize, height))
        else:
            ypercent = height / float(img.size[1])
            wsize = int(float(img.size[0]) * float(ypercent))
            img_new = img.resize((wsize, height))
            if img_new.size[0] < width:
                xpercent = width / float(img.size[0])
                hsize = int(float(img.size[1]) * float(xpercent))
                img_new = img.resize((width, hsize))
        x, y = img_new.size
        left = (x - width) / 2
        top = (y - height) / 2
        right = (x + width) / 2
        bottom = (y + height) / 2
        img = img_new.crop((left, top, right, bottom))
    else:
        img = img.resize((width, height))
    return img


def modify_prompt(prompt, tagged_prompt, type_deepbooru):
    if type_deepbooru == "Add Before":
        return _join_prompt_parts(tagged_prompt, prompt)
    if type_deepbooru == "Add After":
        return _join_prompt_parts(prompt, tagged_prompt)
    if type_deepbooru == "Replace":
        return _clean_commas(tagged_prompt)
    return prompt


def remove_repeated_tags(prompt):
    parts = [tag.strip() for tag in str(prompt or "").split(",") if tag.strip()]
    return ", ".join(dict.fromkeys(parts))


def limit_prompt_tags(prompt, limit_tags, mode):
    clean_prompt = [t.strip() for t in str(prompt or "").split(",") if t.strip()]
    if mode == "Limit":
        clean_prompt = clean_prompt[: int(len(clean_prompt) * limit_tags)]
    elif mode == "Max":
        clean_prompt = clean_prompt[: int(limit_tags)]
    return ", ".join(clean_prompt)


class Script(scripts.Script):
    sorting_priority = 50
    previous_loras = ""
    last_img = []
    real_steps = 0
    version = "1.3-reforge"
    original_prompt = ""
    original_prompts = []
    last_all_prompts = []
    last_all_negatives = []

    def get_files(self, path):
        if not os.path.isdir(path):
            return []
        return sorted(file for file in os.listdir(path) if file.endswith(".txt"))

    def hide_object(self, obj, booru):
        if booru.value in ("konachan", "yande.re"):
            obj.interactive = False
        else:
            obj.interactive = True

    def title(self):
        return "Ranbooru"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def load_gelbooru_credentials(self, booru):
        if booru != "gelbooru":
            return (
                gr.update(visible=False),
                gr.update(visible=False, value=""),
                gr.update(visible=False, value=""),
                gr.update(visible=False, value=""),
                gr.update(visible=False),
            )
        credentials = credentials_manager.get_booru_credentials("gelbooru")
        api_key = credentials.get("api_key", "")
        user_id = credentials.get("user_id", "")
        if credentials_manager.has_credentials("gelbooru"):
            status_text = f"✓ Credentials loaded from: {credentials_manager.credentials_file}"
            return (
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=True, value=status_text),
                gr.update(visible=True, value="Clear saved credentials"),
            )
        return (
            gr.update(visible=True),
            gr.update(visible=True, value=api_key),
            gr.update(visible=True, value=user_id),
            gr.update(visible=False, value=""),
            gr.update(visible=False),
        )

    def clear_gelbooru_credentials(self):
        credentials_manager.clear_booru_credentials("gelbooru")
        return (
            gr.update(visible=True, value=""),
            gr.update(visible=True, value=""),
            gr.update(visible=False, value=""),
            gr.update(visible=False),
        )

    def refresh_ser(self):
        files = self.get_files(user_search_dir)
        return gr.update(choices=files, value=files[0] if files else None)

    def refresh_rem(self):
        files = self.get_files(user_remove_dir)
        return gr.update(choices=files, value=files[0] if files else None)

    def ui(self, is_img2img):
        has_saved = credentials_manager.has_credentials("gelbooru")
        saved_creds = credentials_manager.get_booru_credentials("gelbooru") if has_saved else {}
        initial_status_value = (
            f"✓ Credentials loaded from: {credentials_manager.credentials_file}" if has_saved else ""
        )
        search_files = self.get_files(user_search_dir)
        remove_files = self.get_files(user_remove_dir)

        with InputAccordion(False, label="Ranbooru", elem_id=self.elem_id("ra_enable")) as enabled:
            gr.Markdown(
                "Tip: compatible with **Dynamic Prompts** (`{...}` and `__...__` expand first). "
                "Use `[ranbooru]` (or `[ranbooru:general]`, `[ranbooru:character]`, `[ranbooru:copyright]`, `[ranbooru:artist]`) "
                "anywhere in the prompt, or choose the insert position below.",
                elem_id=self.elem_id("ra_tip"),
            )
            booru = gr.Dropdown(
                ["safebooru", "rule34", "danbooru", "gelbooru", "konachan", "yande.re", "aibooru", "xbooru", "e621"],
                label="Booru",
                value="safebooru",
                elem_id=self.elem_id("ra_booru"),
            )
            insert_position = gr.Radio(
                INSERT_POSITIONS,
                label="Insert Position (when no [ranbooru] placeholder)",
                value="Append (End)",
                elem_id=self.elem_id("ra_insert_position"),
            )
            tag_categories = gr.CheckboxGroup(
                list(TAG_CATEGORIES),
                value=list(DEFAULT_TAG_CATEGORIES),
                label="Tag Categories (Danbooru / AIBooru / e621)",
                elem_id=self.elem_id("ra_tag_categories"),
            )
            exclude_attributes = gr.CheckboxGroup(
                list(ATTRIBUTE_FILTER_GROUPS.keys()),
                value=[],
                label="Exclude Attributes (all boorus)",
                elem_id=self.elem_id("ra_exclude_attributes"),
            )
            max_pages = gr.Slider(label="Max Pages", minimum=1, maximum=100, value=100, step=1)
            gr.Markdown("## Post")
            post_id = gr.Textbox(lines=1, label="Post ID")
            gr.Markdown("## Tags")
            tags = gr.Textbox(lines=1, label="Tags to Search (Pre)")
            remove_tags = gr.Textbox(lines=1, label="Tags to Remove (Post)")
            mature_rating = gr.Radio(
                list(RATINGS["safebooru"].keys()),
                label="Mature Rating",
                value="All",
                elem_id=self.elem_id("ra_mature_rating"),
            )
            remove_bad_tags = gr.Checkbox(label="Remove bad tags", value=True)
            shuffle_tags = gr.Checkbox(label="Shuffle tags", value=True)
            change_dash = gr.Checkbox(label='Convert "_" to spaces', value=False)
            same_prompt = gr.Checkbox(label="Use same prompt for all images", value=False)
            fringe_benefits = gr.Checkbox(
                label="Fringe Benefits",
                value=True,
                visible=False,
                elem_id=self.elem_id("ra_fringe_benefits"),
            )
            with gr.Group(visible=False, elem_id=self.elem_id("ra_gelbooru_creds")) as gelbooru_credentials_group:
                gr.Markdown("### Gelbooru API Credentials")
                api_key = gr.Textbox(
                    lines=1,
                    label="API Key",
                    placeholder="Enter your Gelbooru API key",
                    type="password",
                    visible=not has_saved,
                    value=saved_creds.get("api_key", ""),
                )
                user_id = gr.Textbox(
                    lines=1,
                    label="User ID",
                    placeholder="Enter your Gelbooru user ID",
                    visible=not has_saved,
                    value=saved_creds.get("user_id", ""),
                )
                save_credentials = gr.Checkbox(label="Save credentials", value=False, visible=True)
                credentials_status = gr.Textbox(
                    label="Status",
                    interactive=False,
                    visible=has_saved,
                    value=initial_status_value,
                )
                clear_credentials_btn = gr.Button(
                    "Clear saved credentials",
                    visible=has_saved,
                )
            for _cred_comp in (api_key, user_id, save_credentials, credentials_status, clear_credentials_btn):
                _cred_comp.do_not_save_to_config = True

            limit_tags = gr.Slider(value=1.0, label="Limit tags", minimum=0.05, maximum=1.0, step=0.05)
            max_tags = gr.Slider(value=100, label="Max tags", minimum=1, maximum=100, step=1)
            change_background = gr.Radio(
                ["Don't Change", "Add Background", "Remove Background", "Remove All"],
                label="Change Background",
                value="Don't Change",
            )
            change_color = gr.Radio(
                ["Don't Change", "Colored", "Limited Palette", "Monochrome"],
                label="Change Color",
                value="Don't Change",
            )
            sorting_order = gr.Radio(["Random", "High Score", "Low Score"], label="Sorting Order", value="Random")

            booru.change(get_available_ratings, booru, mature_rating)
            booru.change(show_fringe_benefits, booru, fringe_benefits)
            booru.change(
                fn=self.load_gelbooru_credentials,
                inputs=[booru],
                outputs=[gelbooru_credentials_group, api_key, user_id, credentials_status, clear_credentials_btn],
            )

            gr.Markdown("\n---\n")
            with gr.Group():
                with gr.Accordion("Img2Img", open=False):
                    use_img2img = gr.Checkbox(label="Use img2img", value=False)
                    use_ip = gr.Checkbox(label="Send to Controlnet", value=False)
                    denoising = gr.Slider(value=0.75, label="Denoising", minimum=0.05, maximum=1.0, step=0.05)
                    use_last_img = gr.Checkbox(label="Use last image as img2img", value=False)
                    crop_center = gr.Checkbox(label="Crop Center", value=False)
                    use_deepbooru = gr.Checkbox(label="Use Deepbooru", value=False)
                    type_deepbooru = gr.Radio(
                        ["Add Before", "Add After", "Replace"],
                        label="Deepbooru Tags Position",
                        value="Add Before",
                    )
            with gr.Group():
                with gr.Accordion("File", open=False):
                    use_search_txt = gr.Checkbox(label="Use tags_search.txt", value=False)
                    choose_search_txt = gr.Dropdown(
                        search_files,
                        label="Choose tags_search.txt",
                        value=search_files[0] if search_files else None,
                        allow_custom_value=True,
                    )
                    search_refresh_btn = gr.Button("Refresh")
                    use_remove_txt = gr.Checkbox(label="Use tags_remove.txt", value=False)
                    choose_remove_txt = gr.Dropdown(
                        remove_files,
                        label="Choose tags_remove.txt",
                        value=remove_files[0] if remove_files else None,
                        allow_custom_value=True,
                    )
                    remove_refresh_btn = gr.Button("Refresh")
            with gr.Group():
                with gr.Accordion("Extra", open=False):
                    with gr.Group():
                        mix_prompt = gr.Checkbox(label="Mix prompts", value=False)
                        mix_amount = gr.Slider(value=2, label="Mix amount", minimum=2, maximum=10, step=1)
                    with gr.Group():
                        chaos_mode = gr.Radio(["None", "Chaos", "Less Chaos"], label="Chaos Mode", value="None")
                        chaos_amount = gr.Slider(value=0.5, label="Chaos Amount %", minimum=0.1, maximum=1, step=0.05)
                    with gr.Group():
                        negative_mode = gr.Radio(["None", "Negative"], label="Negative Mode", value="None")
                        use_same_seed = gr.Checkbox(label="Use same seed for all pictures", value=False)
                    with gr.Group():
                        use_cache = gr.Checkbox(label="Use cache", value=True)
        with InputAccordion(False, label="LoRAnado", elem_id=self.elem_id("lo_enable")) as lora_enabled:
            with gr.Group():
                lora_lock_prev = gr.Checkbox(label="Lock previous LoRAs", value=False)
                lora_folder = gr.Textbox(lines=1, label="LoRAs Subfolder")
                lora_amount = gr.Slider(value=1, label="LoRAs Amount", minimum=1, maximum=10, step=1)
            with gr.Group():
                lora_min = gr.Slider(value=-1.0, label="Min LoRAs Weight", minimum=-1.0, maximum=1.0, step=0.1)
                lora_max = gr.Slider(value=1.0, label="Max LoRAs Weight", minimum=-1.0, maximum=1.0, step=0.1)
                lora_custom_weights = gr.Textbox(lines=1, label="LoRAs Custom Weights")

        search_refresh_btn.click(fn=self.refresh_ser, inputs=[], outputs=[choose_search_txt])
        remove_refresh_btn.click(fn=self.refresh_rem, inputs=[], outputs=[choose_remove_txt])
        clear_credentials_btn.click(
            fn=self.clear_gelbooru_credentials,
            inputs=[],
            outputs=[api_key, user_id, credentials_status, clear_credentials_btn],
        )

        return [
            enabled,
            tags,
            booru,
            insert_position,
            tag_categories,
            exclude_attributes,
            remove_bad_tags,
            max_pages,
            change_dash,
            same_prompt,
            fringe_benefits,
            remove_tags,
            use_img2img,
            denoising,
            use_last_img,
            change_background,
            change_color,
            shuffle_tags,
            post_id,
            mix_prompt,
            mix_amount,
            chaos_mode,
            negative_mode,
            chaos_amount,
            limit_tags,
            max_tags,
            sorting_order,
            mature_rating,
            lora_folder,
            lora_amount,
            lora_min,
            lora_max,
            lora_enabled,
            lora_custom_weights,
            lora_lock_prev,
            use_ip,
            use_search_txt,
            use_remove_txt,
            choose_search_txt,
            choose_remove_txt,
            crop_center,
            use_deepbooru,
            type_deepbooru,
            use_same_seed,
            use_cache,
            api_key,
            user_id,
            save_credentials,
        ]

    def check_orientation(self, img):
        x, y = img.size
        if x / y > 1.2:
            return [768, 512]
        if y / x > 1.2:
            return [512, 768]
        return [768, 768]

    def loranado(
        self,
        lora_enabled,
        lora_folder,
        lora_amount,
        lora_min,
        lora_max,
        lora_custom_weights,
        p,
        lora_lock_prev,
        orig_prompts=None,
        orig_hr_prompts=None,
    ):
        lora_prompt = ""
        if not lora_enabled:
            return p
        if lora_lock_prev:
            lora_prompt = self.previous_loras
        else:
            folder = (lora_folder or "").strip()
            if not folder or not os.path.isdir(folder):
                raise ValueError(f"LoRAnado: LoRAs subfolder does not exist: {folder!r}")
            loras = [f.replace(".safetensors", "") for f in os.listdir(folder) if f.endswith(".safetensors")]
            if not loras:
                raise ValueError(f"LoRAnado: No .safetensors files found in {folder!r}")
            weights_list = [w.strip() for w in str(lora_custom_weights or "").split(",") if w.strip()]
            chosen = []
            for idx in range(int(lora_amount)):
                if idx < len(weights_list):
                    lora_weight = float(weights_list[idx])
                else:
                    lora_weight = round(random.uniform(float(lora_min), float(lora_max)), 2)
                picked_lora = random.choice(loras)
                chosen.append(f"<lora:{picked_lora}:{lora_weight}>")
            lora_prompt = " ".join(chosen)
            self.previous_loras = lora_prompt
        if lora_prompt:
            if getattr(p, "all_prompts", None):
                for idx, pr in enumerate(p.all_prompts):
                    p.all_prompts[idx] = f"{lora_prompt} {pr}".strip()
                    if (
                        getattr(p, "enable_hr", False)
                        and getattr(p, "all_hr_prompts", None)
                        and orig_prompts is not None
                        and orig_hr_prompts is not None
                        and idx < len(p.all_hr_prompts)
                        and idx < len(orig_prompts)
                        and idx < len(orig_hr_prompts)
                        and orig_hr_prompts[idx] == orig_prompts[idx]
                    ):
                        p.all_hr_prompts[idx] = p.all_prompts[idx]
                p.prompt = p.all_prompts[0]
            else:
                p.prompt = f"{lora_prompt} {p.prompt or ''}".strip()
        return p

    def random_number(self, sorting_order, size, available_count=None):
        n = min(COUNT if available_count is None else int(available_count), POST_AMOUNT)
        if n <= 0:
            raise ValueError("No posts found with those tags. Try lowering max pages or changing the tags.")
        if size <= 0:
            return []
        replace = size > n
        if sorting_order in ("High Score", "Low Score"):
            weights = np.arange(n, 0, -1, dtype=float)
            weights = weights / weights.sum()
            return [int(idx) for idx in np.random.choice(np.arange(n), size=size, p=weights, replace=replace)]
        if replace:
            return random.choices(range(n), k=size)
        return random.sample(range(n), size)

    def _build_api(self, booru, fringe_benefits, api_key, user_id, save_credentials, session):
        gelbooru_api_key = None
        gelbooru_user_id = None
        if booru == "gelbooru":
            key_text = (api_key or "").strip()
            uid_text = (user_id or "").strip()
            if key_text and uid_text:
                gelbooru_api_key = key_text
                gelbooru_user_id = uid_text
                if save_credentials:
                    credentials_manager.save_booru_credentials("gelbooru", gelbooru_api_key, gelbooru_user_id)
            else:
                saved_credentials = credentials_manager.get_booru_credentials("gelbooru")
                gelbooru_api_key = saved_credentials.get("api_key", "")
                gelbooru_user_id = saved_credentials.get("user_id", "")

        booru_apis = {
            "gelbooru": lambda: Gelbooru(fringe_benefits, gelbooru_api_key, gelbooru_user_id, session=session),
            "rule34": lambda: Rule34(session=session),
            "safebooru": lambda: Safebooru(session=session),
            "danbooru": lambda: Danbooru(session=session),
            "konachan": lambda: Konachan(session=session),
            "yande.re": lambda: Yandere(session=session),
            "aibooru": lambda: AIBooru(session=session),
            "xbooru": lambda: XBooru(session=session),
            "e621": lambda: e621(session=session),
        }
        factory = booru_apis.get(booru) or booru_apis["safebooru"]
        return factory()

    def process(
        self,
        p,
        enabled,
        tags,
        booru,
        insert_position,
        tag_categories,
        exclude_attributes,
        remove_bad_tags,
        max_pages,
        change_dash,
        same_prompt,
        fringe_benefits,
        remove_tags,
        use_img2img,
        denoising,
        use_last_img,
        change_background,
        change_color,
        shuffle_tags,
        post_id,
        mix_prompt,
        mix_amount,
        chaos_mode,
        negative_mode,
        chaos_amount,
        limit_tags,
        max_tags,
        sorting_order,
        mature_rating,
        lora_folder,
        lora_amount,
        lora_min,
        lora_max,
        lora_enabled,
        lora_custom_weights,
        lora_lock_prev,
        use_ip,
        use_search_txt,
        use_remove_txt,
        choose_search_txt,
        choose_remove_txt,
        crop_center,
        use_deepbooru,
        type_deepbooru,
        use_same_seed,
        use_cache,
        api_key,
        user_id,
        save_credentials,
    ):
        raw_all_prompts = getattr(p, "all_prompts", None)
        if raw_all_prompts:
            orig_prompts = [str(item) for item in raw_all_prompts]
        elif isinstance(p.prompt, list):
            orig_prompts = [str(item) for item in p.prompt] or [""]
        else:
            orig_prompts = [str(p.prompt or "")]
        total = max(len(orig_prompts), 1)
        p.all_prompts = list(orig_prompts)

        raw_all_neg = getattr(p, "all_negative_prompts", None)
        if raw_all_neg:
            orig_negatives = [str(item) for item in raw_all_neg]
        elif isinstance(p.negative_prompt, list):
            orig_negatives = [str(item) for item in p.negative_prompt] or [""]
        else:
            orig_negatives = [str(p.negative_prompt or "")]
        while len(orig_negatives) < total:
            orig_negatives.append(orig_negatives[-1] if orig_negatives else "")
        orig_negatives = orig_negatives[:total]
        p.all_negative_prompts = list(orig_negatives)

        has_hr_prompts = getattr(p, "all_hr_prompts", None) is not None
        orig_hr_prompts = list(p.all_hr_prompts) if has_hr_prompts else []
        while has_hr_prompts and len(orig_hr_prompts) < total:
            orig_hr_prompts.append(orig_prompts[len(orig_hr_prompts)])

        has_hr_neg = getattr(p, "all_hr_negative_prompts", None) is not None
        orig_hr_negatives = list(p.all_hr_negative_prompts) if has_hr_neg else []
        while has_hr_neg and len(orig_hr_negatives) < total:
            orig_hr_negatives.append(orig_negatives[len(orig_hr_negatives)])

        self.original_prompts = list(orig_prompts)
        self.original_prompt = orig_prompts[0]
        self.last_all_prompts = list(orig_prompts)
        self.last_all_negatives = list(orig_negatives)

        if not enabled:
            if lora_enabled:
                self.loranado(
                    lora_enabled, lora_folder, lora_amount, lora_min, lora_max,
                    lora_custom_weights, p, lora_lock_prev,
                    orig_prompts=orig_prompts, orig_hr_prompts=orig_hr_prompts,
                )
            return

        check_exception(booru, {"tags": tags, "post_id": post_id, "mature_rating": mature_rating})

        bad_tags = list(DEFAULT_BAD_TAGS) if remove_bad_tags else []
        if remove_tags:
            bad_tags.extend([t.strip() for t in remove_tags.split(",") if t.strip()])
        if use_remove_txt and choose_remove_txt:
            rem_path = os.path.join(user_remove_dir, choose_remove_txt)
            if os.path.isfile(rem_path):
                with open(rem_path, "r", encoding="utf-8") as f:
                    bad_tags.extend([t.strip() for t in f.read().split(",") if t.strip()])

        bg_addition = ""
        background_options = {
            "Add Background": ("detailed_background," + random.choice(["outdoors", "indoors"]), COLORED_BG),
            "Remove Background": ("plain_background,simple_background," + random.choice(COLORED_BG), ADD_BG),
            "Remove All": ("", COLORED_BG + ADD_BG),
        }
        if change_background in background_options:
            bg_addition, tags_to_remove = background_options[change_background]
            bad_tags.extend(tags_to_remove)

        color_addition = ""
        color_options = {
            "Colored": BW_BG,
            "Limited Palette": "(limited_palette:1.3)",
            "Monochrome": ", ".join(BW_BG),
        }
        if change_color in color_options:
            color_option = color_options[change_color]
            if isinstance(color_option, list):
                bad_tags.extend(color_option)
            else:
                color_addition = color_option

        search_tags_input = (tags or "").strip()
        if use_search_txt and choose_search_txt:
            srch_path = os.path.join(user_search_dir, choose_search_txt)
            if os.path.isfile(srch_path):
                with open(srch_path, "r", encoding="utf-8") as f:
                    lines = [ln.strip().replace(" ", "") for ln in f.read().splitlines() if ln.strip()]
                if lines:
                    selected_tags = random.choice(lines)
                    search_tags_input = f"{search_tags_input},{selected_tags}" if search_tags_input else selected_tags

        query_tags = _build_query_tags(booru, search_tags_input, mature_rating)
        clean_post_id = (post_id or "").strip()

        session = _build_session(use_cache)
        try:
            api_url = self._build_api(booru, fringe_benefits, api_key, user_id, save_credentials, session)
            print(f"Using {booru}")
            if clean_post_id:
                data = api_url.get_post(query_tags, max_pages, clean_post_id)
            else:
                data = api_url.get_data(query_tags, max_pages)
            print(api_url.last_url or api_url.booru_url)

            posts = list(data.get("post") or [])
            if not posts:
                raise ValueError("No posts found with those tags. Try lowering max pages or changing the tags.")

            for post in posts:
                if post.get("score") is None:
                    post["score"] = 0
            if sorting_order == "High Score":
                posts = sorted(posts, key=lambda k: k.get("score", 0), reverse=True)
            elif sorting_order == "Low Score":
                posts = sorted(posts, key=lambda k: k.get("score", 0))

            if clean_post_id:
                print(f"Using post ID: {clean_post_id}")
                picked_indices = [0] * total
            else:
                picked_indices = self.random_number(sorting_order, total, available_count=len(posts))
                if same_prompt:
                    picked_indices = [picked_indices[0]] * total

            chosen_tag_pairs = []
            preview_urls = []
            last_post = posts[picked_indices[0]]
            for pos_idx in picked_indices:
                chosen_post = posts[pos_idx]
                mix_list = None
                if mix_prompt and not same_prompt and not clean_post_id:
                    mix_picks = self.random_number(sorting_order, int(mix_amount), available_count=len(posts))
                    mix_list = [posts[m] for m in mix_picks]
                tags_str, cat_tags = select_post_tags(
                    chosen_post,
                    enabled_categories=tag_categories,
                    bad_tags=bad_tags,
                    exclude_attributes=exclude_attributes,
                    shuffle_tags=shuffle_tags,
                    change_dash=change_dash,
                    limit_tags=limit_tags,
                    max_tags=max_tags,
                    mix_posts=mix_list,
                )
                extra_suffix = _join_prompt_parts(bg_addition, color_addition)
                tags_with_env = _join_prompt_parts(tags_str, extra_suffix)
                chosen_tag_pairs.append((tags_with_env, cat_tags))
                preview_urls.append(chosen_post.get("file_url", "https://pic.re/image"))
                last_post = chosen_post
                if DEBUG:
                    print(chosen_post)

            last_img = []
            if use_img2img or use_deepbooru:
                image_urls = [last_post.get("file_url", "https://pic.re/image")] if use_last_img else preview_urls
                for img_url in image_urls:
                    response = session.get(img_url, headers=api_url.headers, timeout=HTTP_TIMEOUT)
                    response.raise_for_status()
                    last_img.append(Image.open(BytesIO(response.content)))
        finally:
            session.close()

        new_prompts = []
        new_negatives = []
        new_hr_prompts = list(orig_hr_prompts)
        new_hr_negatives = list(orig_hr_negatives)

        for idx in range(total):
            base_pos = orig_prompts[idx]
            base_neg = orig_negatives[idx]
            tags_str, cat_tags = chosen_tag_pairs[idx]

            composed_pos = compose_prompt(base_pos, tags_str, position=insert_position, category_tags=cat_tags)
            composed_neg = base_neg

            if chaos_mode in ("Chaos", "Less Chaos"):
                chaos_seed_neg = "" if chaos_mode == "Less Chaos" else base_neg
                chaos_pos, chaos_neg = generate_chaos(composed_pos, chaos_seed_neg, chaos_amount)
                composed_pos = chaos_pos
                composed_neg = _join_prompt_parts(base_neg, chaos_neg) if chaos_mode == "Less Chaos" else chaos_neg

            if negative_mode == "Negative":
                composed_pos = compose_prompt(base_pos, "", category_tags={}) if _PLACEHOLDER_RE.search(base_pos) else base_pos
                composed_neg = _join_prompt_parts(composed_neg, tags_str)

            new_prompts.append(composed_pos)
            new_negatives.append(composed_neg)

            if has_hr_prompts and idx < len(new_hr_prompts):
                hr_base = orig_hr_prompts[idx]
                if _PLACEHOLDER_RE.search(hr_base):
                    hr_composed = compose_prompt(hr_base, tags_str, position=insert_position, category_tags=cat_tags)
                    new_hr_prompts[idx] = hr_composed if negative_mode != "Negative" else hr_base
                elif hr_base == base_pos or not hr_base.strip():
                    new_hr_prompts[idx] = composed_pos

            if has_hr_neg and idx < len(new_hr_negatives):
                hr_neg_base = orig_hr_negatives[idx]
                if hr_neg_base == base_neg or not hr_neg_base.strip():
                    new_hr_negatives[idx] = composed_neg

        if use_deepbooru and not use_img2img and last_img:
            self.last_img = last_img
            tagged_prompts = self.use_autotagger("deepbooru", base_prompts=orig_prompts)
            for idx in range(total):
                tag_idx = idx if idx < len(tagged_prompts) else 0
                new_prompts[idx] = remove_repeated_tags(modify_prompt(new_prompts[idx], tagged_prompts[tag_idx], type_deepbooru))

        p.all_prompts = new_prompts
        p.all_negative_prompts = new_negatives
        p.prompt = new_prompts[0]
        p.negative_prompt = new_negatives[0]
        if has_hr_prompts:
            p.all_hr_prompts = new_hr_prompts
            if getattr(p, "enable_hr", False) and hasattr(p, "hr_prompt"):
                p.hr_prompt = new_hr_prompts[0]
        if has_hr_neg:
            p.all_hr_negative_prompts = new_hr_negatives
            if getattr(p, "enable_hr", False) and hasattr(p, "hr_negative_prompt"):
                p.hr_negative_prompt = new_hr_negatives[0]

        if use_same_seed and getattr(p, "all_seeds", None):
            base_seed = p.all_seeds[0]
            p.all_seeds = [base_seed] * len(p.all_prompts)
            p.seed = base_seed

        if lora_enabled:
            self.loranado(
                lora_enabled, lora_folder, lora_amount, lora_min, lora_max,
                lora_custom_weights, p, lora_lock_prev,
                orig_prompts=new_prompts, orig_hr_prompts=new_hr_prompts,
            )

        self.last_all_prompts = list(p.all_prompts)
        self.last_all_negatives = list(p.all_negative_prompts)

        if use_img2img and last_img:
            if not use_ip:
                self.real_steps = p.steps
                p.steps = 1
                self.last_img = last_img
            else:
                controlNetModule = importlib.import_module("extensions.sd-webui-controlnet.scripts.external_code", "external_code")
                controlNetList = controlNetModule.get_all_units_in_processing(p)
                copied_network = controlNetList[0].__dict__.copy()
                copied_network["enabled"] = True
                copied_network["weight"] = denoising
                copied_network["image"]["image"] = np.array(last_img[0])
                controlNetModule.update_cn_script_in_processing(p, [copied_network] + controlNetList[1:])

    def postprocess(
        self,
        p,
        processed,
        enabled,
        tags,
        booru,
        insert_position,
        tag_categories,
        exclude_attributes,
        remove_bad_tags,
        max_pages,
        change_dash,
        same_prompt,
        fringe_benefits,
        remove_tags,
        use_img2img,
        denoising,
        use_last_img,
        change_background,
        change_color,
        shuffle_tags,
        post_id,
        mix_prompt,
        mix_amount,
        chaos_mode,
        negative_mode,
        chaos_amount,
        limit_tags,
        max_tags,
        sorting_order,
        mature_rating,
        lora_folder,
        lora_amount,
        lora_min,
        lora_max,
        lora_enabled,
        lora_custom_weights,
        lora_lock_prev,
        use_ip,
        use_search_txt,
        use_remove_txt,
        choose_search_txt,
        choose_remove_txt,
        crop_center,
        use_deepbooru,
        type_deepbooru,
        use_same_seed,
        use_cache,
        api_key,
        user_id,
        save_credentials,
    ):
        if use_img2img and not use_ip and enabled and self.last_img:
            print("Using pictures")
            if crop_center:
                width, height = p.width, p.height
                self.last_img = [resize_image(img, width, height, cropping=True) for img in self.last_img]
            else:
                width, height = self.check_orientation(self.last_img[0])
            final_prompts = list(self.last_all_prompts or getattr(p, "all_prompts", None) or [p.prompt])
            if use_deepbooru:
                tagged_prompts = self.use_autotagger("deepbooru", base_prompts=final_prompts)
                final_prompts = [
                    remove_repeated_tags(modify_prompt(pr, tagged_prompts[min(i, len(tagged_prompts) - 1)], type_deepbooru))
                    for i, pr in enumerate(final_prompts)
                ]
            final_neg = list(self.last_all_negatives or getattr(p, "all_negative_prompts", None) or [p.negative_prompt])
            proc_p = StableDiffusionProcessingImg2Img(
                sd_model=shared.sd_model,
                outpath_samples=shared.opts.outdir_samples or shared.opts.outdir_img2img_samples,
                outpath_grids=shared.opts.outdir_grids or shared.opts.outdir_img2img_grids,
                prompt=final_prompts if len(final_prompts) > 1 else final_prompts[0],
                negative_prompt=final_neg if len(final_neg) > 1 else final_neg[0],
                seed=p.seed,
                sampler_name=p.sampler_name,
                scheduler=p.scheduler,
                batch_size=p.batch_size,
                n_iter=p.n_iter,
                steps=self.real_steps or p.steps,
                cfg_scale=p.cfg_scale,
                width=width,
                height=height,
                init_images=self.last_img,
                denoising_strength=denoising,
            )
            proc = process_images(proc_p)
            processed.images = proc.images
            processed.infotexts = proc.infotexts
            if use_last_img:
                processed.images.append(self.last_img[0])
            else:
                for num, img in enumerate(self.last_img):
                    processed.images.append(img)
                    if num + 1 < len(proc.infotexts):
                        processed.infotexts.append(proc.infotexts[num + 1])

    def use_autotagger(self, model, base_prompts=None):
        if model == "deepbooru":
            orig_prompts = list(base_prompts or self.original_prompts or [self.original_prompt])
            deepbooru.model.start()
            try:
                final_prompts = []
                for idx, img in enumerate(self.last_img):
                    base = orig_prompts[idx] if idx < len(orig_prompts) else orig_prompts[-1]
                    final_prompts.append(_join_prompt_parts(base, deepbooru.model.tag_multi(img)))
                return final_prompts
            finally:
                deepbooru.model.stop()
        return []
